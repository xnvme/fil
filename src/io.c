#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <libfil.h>
#include <fil_io.h>
#include <fil_opends.h>
#include <fil_iter.h>
#include <fil_time.h>
#include <fil_util.h>

#include <libxal.h>
#include <libxnvme.h>

#ifdef FIL_CUDA_ENABLED
#include <cuda_runtime.h>
#include <cufile.h>
#endif

#define FIL_LEASE_WAIT_MS 5000
#define FIL_LEASE_INTERVAL_MS 10

/**
 * Queue completion callback: reap a finished read, tally any failure into the
 * error counter passed at queue setup, and release the context. Registered once
 * per queue in _xnvme_setup.
 */
void
fil_io_cb(struct xnvme_cmd_ctx *ctx, void *cb_arg)
{
	uint32_t *errors = cb_arg;

	if (xnvme_cmd_ctx_cpl_status(ctx)) {
		xnvme_cmd_ctx_pr(ctx, XNVME_PR_DEF);
		(*errors)++;
	}
	xnvme_queue_put_cmd_ctx(ctx->async.queue, ctx);
}

static struct fil_file *
fil_next_file(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id, uint32_t buf_id)
{
	uint64_t pos = iter->data->order[iter->data->index++ % iter->data->n_entries];

	iter->output->labels[buf_id + dev_id * device->n_buffers] = device->files[pos].label;

	return &device->files[pos];
}

static void
fil_count_file(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id, uint32_t buf_id,
	       uint64_t nbytes)
{
	iter->output->buf_len[buf_id + dev_id * device->n_buffers] = nbytes;
	iter->stats->bytes += nbytes;
}

static void
_lease_backoff(uint32_t *waited)
{
	struct timespec interval = {.tv_nsec = FIL_LEASE_INTERVAL_MS * 1000000L};

	nanosleep(&interval, NULL);
	*waited += FIL_LEASE_INTERVAL_MS;
}

/// Writers of the file wait for _lease_drop(), which also cleans up on error
static int
_lease_take(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id, uint32_t buf_id,
	    struct fil_lease **out)
{
	struct fil_lease *lease = &device->leases[buf_id];
	struct xal_extents *extents;
	struct xal_inode *inode;
	char path[PATH_MAX];
	uint32_t waited;
	int err;

	lease->file = fil_next_file(iter, device, dev_id, buf_id);
	err = fil_file_path(device, lease->file, path, sizeof(path));
	if (err) {
		return err;
	}

	lease->fd = open(path, O_RDONLY | O_CLOEXEC);
	if (lease->fd == -1) {
		err = errno;
		fprintf(stderr, "Could not open %s: %d\n", path, err);
		return err;
	}

	waited = 0;
	while ((err = xal_extents_attach_fd(device->xal, NULL, lease->fd, &inode)) == -EAGAIN &&
	       waited < FIL_LEASE_WAIT_MS) {
		_lease_backoff(&waited);
	}
	if (err) {
		fprintf(stderr, "xal_extents_attach_fd(%s): %d%s\n", path, err,
			err == -EAGAIN ? ", the file stayed open for writing" : "");
		return -err;
	}
	lease->inode = inode;

	// -EAGAIN while xal recalls the map after a lease break
	waited = 0;
	while ((err = xal_extents_acquire(device->xal, lease->inode, &extents)) == -EAGAIN &&
	       waited < FIL_LEASE_WAIT_MS) {
		_lease_backoff(&waited);
	}
	if (err) {
		fprintf(stderr, "xal_extents_acquire(%s): %d\n", path, err);
		return -err;
	}
	lease->extents = extents;

	fil_count_file(iter, device, dev_id, buf_id, lease->inode->size);

	*out = lease;
	return 0;
}

/// ESTALE when a writer got past the lease, so the data read may not be the file's
static int
_lease_drop(struct fil_dev *device, struct fil_lease *lease)
{
	uint32_t waited = 0;
	int err = 0, rc;

	if (lease->extents) {
		rc = xal_extents_release(device->xal, lease->inode);
		lease->extents = NULL;
		if (rc) {
			err = -rc;
		}
	}
	if (lease->inode) {
		// -EBUSY while xal revokes the lease after a break
		while ((rc = xal_extents_detach_fd(device->xal, lease->inode)) == -EBUSY &&
		       waited < FIL_LEASE_WAIT_MS) {
			_lease_backoff(&waited);
		}
		if (rc) {
			fprintf(stderr, "xal_extents_detach_fd(): %d\n", rc);
			err = err && err != ESTALE ? err : -rc;
		}
		lease->inode = NULL;
	}
	if (lease->fd != -1) {
		close(lease->fd);
		lease->fd = -1;
	}
	return err;
}

static int
_leases_drop(struct fil_iter *iter)
{
	int err = 0;

	for (uint32_t i = 0; i < iter->n_devs; i++) {
		struct fil_dev *device = iter->devs[i];

		for (uint32_t j = 0; j < device->n_buffers; j++) {
			int rc;

			if (device->leases[j].fd == -1) {
				continue;
			}
			rc = _lease_drop(device, &device->leases[j]);
			if (rc && (!err || err == ESTALE)) {
				err = rc;
			}
		}
	}
	return err;
}

/** Convert an extent's starting FS block to a device LBA. */
static uint64_t
fil_extent_slba(struct fil_dev *device, const struct xal_extent *extent, uint64_t blocksize)
{
	return xal_fsbno_offset(device->xal, extent->start_block) / blocksize;
}

/// A path's way of filling a buffer, called with the path's own argument
struct fil_cmd_ops {
	/// Issues a command reading 'nblocks' blocks from 'slba' into byte 'off' of the buffer
	int (*read)(void *arg, uint64_t slba, uint64_t nblocks, uint64_t off);
	/// Zeroes 'nbytes' at byte 'off' of the buffer
	int (*zero)(void *arg, uint64_t off, uint64_t nbytes);
};

/**
 * Lay 'file' out in its buffer as the file system reads it: each extent at its
 * offset in the file, read in commands of at most 'io_nblocks' blocks, with
 * extents adjacent both in the file and on the device merged. Holes and
 * unwritten extents read as zeros, and blocks past the one holding EOF are not
 * read. Extents come sorted by offset and do not overlap.
 */
static int
_file_cmds(struct fil_iter *iter, struct fil_dev *device, const struct fil_lease *lease,
	   uint64_t blocksize, uint32_t io_nblocks, const struct fil_cmd_ops *ops, void *arg)
{
	const char *name = device->paths + lease->file->path;
	uint32_t xal_blksize = xal_get_sb_blocksize(device->xal);
	uint32_t count = lease->extents->count;
	uint64_t end = (lease->inode->size + xal_blksize - 1) / xal_blksize * xal_blksize;
	uint64_t slba = 0, run = 0, off = 0, pos = 0;
	int err;

	if (end > iter->buffer_size) {
		fprintf(stderr, "File %s/%s does not fit its buffer of %lu bytes\n",
			device->data_dir, name, iter->buffer_size);
		return EFBIG;
	}

	// The run of 'run' blocks from 'slba' lands at byte 'off', and the file is laid out
	// up to byte 'pos'. The pass after the last extent issues the final run and zeroes
	// any hole up to EOF.
	for (uint32_t k = 0; k <= count; k++) {
		uint64_t ext_off = end, ext_nbytes = 0, ext_slba = 0;
		bool unwritten = false;

		if (k < count) {
			const struct xal_extent *ext =
				xal_extent_at(device->xal, lease->extents->extent_idx + k);

			if (!ext) {
				return EINVAL;
			}
			ext_off = ext->start_offset * xal_blksize;
			if (ext_off < pos) {
				fprintf(stderr,
					"The extents of %s/%s overlap or are out of order\n",
					device->data_dir, name);
				return EINVAL;
			}
			if (ext_off >= end) {
				continue;
			}
			if (ext->flag & XAL_EXTENT_NOADDR) {
				fprintf(stderr,
					"An extent of %s/%s has no address on the device\n",
					device->data_dir, name);
				return EIO;
			}
			ext_nbytes = ext->nblocks * xal_blksize;
			if (ext_nbytes > end - ext_off) {
				ext_nbytes = end - ext_off;
			}
			ext_slba = fil_extent_slba(device, ext, blocksize);
			unwritten = ext->flag & XAL_EXTENT_UNWRITTEN;
			if (!unwritten && run && ext_off == pos && ext_slba == slba + run) {
				run += ext_nbytes / blocksize;
				pos += ext_nbytes;
				continue;
			}
		}
		while (run) {
			uint64_t n = run < io_nblocks ? run : io_nblocks;

			err = ops->read(arg, slba, n, off);
			if (err) {
				return err;
			}
			slba += n;
			run -= n;
			off += n * blocksize;
		}
		if (ext_off > pos) {
			err = ops->zero(arg, pos, ext_off - pos);
			if (err) {
				return err;
			}
		}
		pos = ext_off + ext_nbytes;
		if (unwritten) {
			err = ops->zero(arg, ext_off, ext_nbytes);
			if (err) {
				return err;
			}
			continue;
		}
		slba = ext_slba;
		run = ext_nbytes / blocksize;
		off = ext_off;
	}
	return 0;
}

struct fil_cpu_cmd_arg {
	struct fil_iter *iter;
	struct xnvme_queue *queue;
	uint8_t *buffer;
	uint64_t blocksize;
	uint32_t nsid;
	bool on_device; ///< The buffers are in GPU memory, as for aisio-p2p
	bool zeroed;    ///< A cudaMemset() has been issued that may not have finished
};

/// Submits a read; fil_io_cb reaps it, and a full queue is drained by poking it
static int
_cpu_cmd(void *arg, uint64_t slba, uint64_t nblocks, uint64_t off)
{
	struct fil_cpu_cmd_arg *a = arg;
	struct xnvme_cmd_ctx *ctx;
	int err;

	while ((ctx = xnvme_queue_get_cmd_ctx(a->queue)) == NULL) {
		xnvme_queue_poke(a->queue, 0);
	}

	ctx->cmd.common.opcode = XNVME_SPEC_NVM_OPC_READ;
	ctx->cmd.common.nsid = a->nsid;
	ctx->cmd.nvm.slba = slba;
	ctx->cmd.nvm.nlb = nblocks - 1;

	do {
		err = xnvme_cmd_pass(ctx, a->buffer + off, nblocks * a->blocksize, NULL, 0);
		if (err == -EBUSY || err == -EAGAIN) {
			xnvme_queue_poke(a->queue, 0);
		}
	} while (err == -EBUSY || err == -EAGAIN);
	if (err) {
		fprintf(stderr, "Failed to submit, err: %d\n", err);
		xnvme_queue_put_cmd_ctx(a->queue, ctx);
		return err;
	}
	a->iter->stats->io++;
	return 0;
}

static int
_cpu_zero(void *arg, uint64_t off, uint64_t nbytes)
{
	struct fil_cpu_cmd_arg *a = arg;

	if (a->on_device) {
#ifdef FIL_CUDA_ENABLED
		int err = cudaMemset(a->buffer + off, 0, nbytes);

		if (err) {
			fprintf(stderr, "cudaMemset(): %d\n", err);
			return err;
		}
		a->zeroed = true;
		return 0;
#else
		return ENOTSUP;
#endif
	}
	memset(a->buffer + off, 0, nbytes);
	return 0;
}

static const struct fil_cmd_ops cpu_ops = {.read = _cpu_cmd, .zero = _cpu_zero};

/**
 * Submit all of a device's per-buffer reads. Always drains the queue before
 * returning -- including on the error path -- so no outstanding command is
 * left referencing a buffer, and only then drops the leases.
 */
static int
_submit_device(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id)
{
	uint64_t blocksize = xnvme_dev_get_geo(device->dev)->lba_nbytes;
	struct fil_cpu_cmd_arg arg = {
		.iter = iter,
		.queue = device->queue,
		.blocksize = blocksize,
		.nsid = xnvme_dev_get_nsid(device->dev),
		.on_device = iter->type == FIL_P2P,
	};
	uint32_t io_nblocks = iter->opts->iosize / blocksize;
	int err = 0, drop_err;

	for (uint32_t j = 0; j < device->n_buffers; j++) {
		struct fil_lease *lease;

		err = _lease_take(iter, device, dev_id, j, &lease);
		if (err) {
			goto drain;
		}
		arg.buffer = device->buffers[j];
		err = _file_cmds(iter, device, lease, blocksize, io_nblocks, &cpu_ops, &arg);
		if (err) {
			goto drain;
		}
	}

drain:
	xnvme_queue_drain(device->queue);
#ifdef FIL_CUDA_ENABLED
	// cudaMemset() on device memory returns before it is done
	if (arg.zeroed) {
		int sync_err = cudaDeviceSynchronize();

		if (sync_err) {
			fprintf(stderr, "cudaDeviceSynchronize(): %d\n", sync_err);
			err = err ? err : sync_err;
		}
	}
#endif
	drop_err = _leases_drop(iter);
	return err ? err : drop_err;
}

#ifdef FIL_CUDA_ENABLED
static int
_copy_buffers_to_gpu(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id)
{
	uint32_t slot;
	int err;

	for (uint32_t i = 0; i < device->n_buffers; i++) {
		slot = i + dev_id * device->n_buffers;
		err = cudaMemcpy(device->gpu_buffers[i], device->buffers[i],
				 iter->output->buf_len[slot], cudaMemcpyHostToDevice);
		if (err) {
			fprintf(stderr, "Could not copy data to GPU memory, err: %d\n", err);
			return err;
		}
	}
	return 0;
}
#endif

int
fil_cpu_submit(struct fil_iter *iter)
{
	struct timespec start, end;
	int err;

	for (uint32_t i = 0; i < iter->n_devs; i++) {
		struct fil_dev *device = iter->devs[i];

		device->io_errors = 0;
		clock_gettime(CLOCK_MONOTONIC_RAW, &start);

		err = _submit_device(iter, device, i);
#ifdef FIL_CUDA_ENABLED
		if (!err && iter->opts->copy_to_gpu) {
			err = _copy_buffers_to_gpu(iter, device, i);
		}
#endif

		clock_gettime(CLOCK_MONOTONIC_RAW, &end);
		iter->stats->io_time += ELAPSED(start, end);
		if (err) {
			return err;
		}
		if (device->io_errors) {
			fprintf(stderr, "IO failed: %u\n", device->io_errors);
			return -EIO;
		}
	}
	return 0;
}

#ifdef FIL_CUDA_ENABLED
struct fil_gpu_cmd_arg {
	struct fil_gpu_io *gpu_io;
	const char *name;
	uint8_t *buffer;
	uint64_t blocksize;
	uint32_t buf_id;
};

/// Writes a read: PRP1 at byte 'off' of the buffer, PRP2 at the next page or the PRP list
static int
_gpu_cmd(void *arg, uint64_t slba, uint64_t nblocks, uint64_t off)
{
	struct fil_gpu_cmd_arg *a = arg;
	struct fil_gpu_io *gpu_io = a->gpu_io;
	const uint64_t *pages = gpu_io->page_iova + a->buf_id * gpu_io->npages;
	uint64_t nbytes = nblocks * a->blocksize;
	uint64_t page = off / FIL_PRP_PAGE_SIZE;
	uint64_t npages = nbytes / FIL_PRP_PAGE_SIZE;
	uint64_t entry = page + 1;
	union xnvme_spec_sqe *cmd;

	// _file_cmds() keeps a file in its buffer, and a command is at least a file system
	// block, so this holds unless that sizing changes
	if (gpu_io->n_io == gpu_io->n_cmds) {
		fprintf(stderr, "File %s needs more than the %u commands of a batch\n", a->name,
			gpu_io->n_cmds);
		return EINVAL;
	}

	cmd = &gpu_io->cmds_host[gpu_io->n_io++];
	cmd->nvm.slba = slba;
	cmd->nvm.nlb = nblocks - 1;
	cmd->common.dptr.prp.prp1 = pages[page];
	if (npages == 1) {
		cmd->common.dptr.prp.prp2 = 0;
	} else if (npages == 2) {
		cmd->common.dptr.prp.prp2 = pages[entry];
	} else {
		cmd->common.dptr.prp.prp2 = gpu_io->list_iova[a->buf_id * gpu_io->list_npages +
							      entry / gpu_io->list_stride] +
					    (entry % gpu_io->list_stride) * sizeof(uint64_t);
	}
	return 0;
}

/// Ordered before the reads, as both go to the default stream
static int
_gpu_zero(void *arg, uint64_t off, uint64_t nbytes)
{
	struct fil_gpu_cmd_arg *a = arg;
	int err;

	err = cudaMemset(a->buffer + off, 0, nbytes);
	if (err) {
		fprintf(stderr, "cudaMemset(): %d\n", err);
	}
	return err;
}

static const struct fil_cmd_ops gpu_ops = {.read = _gpu_cmd, .zero = _gpu_zero};

int
fil_gpu_submit(struct fil_iter *iter)
{
	struct timespec start, end;
	struct fil_dev *device;
	uint32_t dev_id;
	int err;

	uint64_t blocksizes[iter->n_devs];
	uint32_t io_nblocks[iter->n_devs];

	for (uint32_t i = 0; i < iter->n_devs; i++) {
		blocksizes[i] = xnvme_dev_get_geo(iter->devs[i]->dev)->lba_nbytes;
		io_nblocks[i] = iter->opts->iosize / blocksizes[i];
		iter->devs[i]->gpu_io.n_io = 0;
	}

	clock_gettime(CLOCK_MONOTONIC_RAW, &start);
	FIL_TIME_BEGIN(iter);
	for (uint32_t i = 0; i < iter->opts->batch_size; i++) {
		struct fil_gpu_cmd_arg arg;
		struct fil_lease *lease;

		dev_id = i % iter->n_devs;
		device = iter->devs[dev_id];
		arg = (struct fil_gpu_cmd_arg){
			.gpu_io = &device->gpu_io,
			.blocksize = blocksizes[dev_id],
			.buf_id = device->buf++ % device->n_buffers,
		};
		arg.buffer = device->buffers[arg.buf_id];

		err = _lease_take(iter, device, dev_id, arg.buf_id, &lease);
		if (err) {
			goto fail;
		}
		arg.name = device->paths + lease->file->path;
		FIL_TIME_TICK(iter, prep_meta_time);

		err = _file_cmds(iter, device, lease, blocksizes[dev_id], io_nblocks[dev_id],
				 &gpu_ops, &arg);
		if (err) {
			goto fail;
		}
		FIL_TIME_TICK(iter, prep_cmds_time);
	}
	clock_gettime(CLOCK_MONOTONIC_RAW, &end);
	iter->stats->prep_time += ELAPSED(start, end);

	for (uint32_t i = 0; i < iter->n_devs; i++) {
		iter->stats->io += iter->devs[i]->gpu_io.n_io;
	}

	clock_gettime(CLOCK_MONOTONIC_RAW, &start);
	FIL_TIME_BEGIN(iter);
	for (uint32_t i = 0; i < iter->n_devs; i++) {
		device = iter->devs[i];

		if (!device->gpu_io.n_io) {
			continue;
		}
		err = cudaMemcpy(device->gpu_io.cmds_dev, device->gpu_io.cmds_host,
				 sizeof(union xnvme_spec_sqe) * device->gpu_io.n_io,
				 cudaMemcpyHostToDevice);
		if (err) {
			fprintf(stderr, "cudaMemcpy failed: %d\n", err);
			goto fail;
		}
	}
	FIL_TIME_TICK(iter, io_memcpy_time);
	FIL_TIME_KERNEL_START(iter);
	for (uint32_t i = 0; i < iter->n_devs; i++) {
		struct fil_dev *device = iter->devs[i];

		if (!device->gpu_io.n_io) {
			continue;
		}
		gpu_io_launch(device->cuda_queues_dev, iter->opts->gpu_nqueues,
			      device->gpu_io.cmds_dev, device->gpu_io.n_io,
			      iter->opts->queue_depth);
	}
	FIL_TIME_KERNEL_END(iter);
	err = cudaDeviceSynchronize();
	if (err) {
		fprintf(stderr, "cudaDeviceSynchronize failed: %d\n", err);
		goto fail;
	}
	FIL_TIME_TICK(iter, io_sync_time);
	FIL_TIME_KERNEL_ELAPSED(iter);
	err = _leases_drop(iter);
	clock_gettime(CLOCK_MONOTONIC_RAW, &end);
	iter->stats->io_time += ELAPSED(start, end);
	return err;

fail:
	_leases_drop(iter);
	return err;
}
#else
int
fil_gpu_submit(struct fil_iter *FIL_UNUSED(iter))
{
	return ENOTSUP;
}
#endif

// Records the size the file has now, not the one it was listed with
static int
fil_open_file(struct fil_iter *iter, struct fil_dev *device, uint32_t dev_id, uint32_t buf_id,
	      struct fil_file *file, int flags, int *fd, uint64_t *size)
{
	char *path = device->file_io->path;
	struct stat st;
	int err;

	err = fil_file_path(device, file, path, sizeof(device->file_io->path));
	if (err) {
		return err;
	}

	*fd = open(path, flags);
	if (*fd == -1) {
		err = errno;
		fprintf(stderr, "Could not open %s, err: %d\n", path, err);
		return err;
	}
	if (fstat(*fd, &st) == -1) {
		err = errno;
		fprintf(stderr, "Could not stat %s, err: %d\n", path, err);
		close(*fd);
		return err;
	}
	if ((uint64_t)st.st_size > iter->buffer_size) {
		fprintf(stderr, "%s grew to %ld bytes, past its buffer of %lu\n", path, st.st_size,
			iter->buffer_size);
		close(*fd);
		return EFBIG;
	}

	*size = st.st_size;
	fil_count_file(iter, device, dev_id, buf_id, *size);
	return 0;
}

/** Open the next file for read 'i' of the batch, and hand out the buffer it goes in */
int
fil_open_next(struct fil_iter *iter, uint32_t i, int flags, void **buffer, int *fd, uint64_t *size)
{
	uint32_t dev_id = i % iter->n_devs;
	struct fil_dev *device = iter->devs[dev_id];
	uint32_t buf_id = device->buf++ % device->n_buffers;
	struct fil_file *file = fil_next_file(iter, device, dev_id, buf_id);

	*buffer = device->buffers[buf_id];
	iter->stats->io++;

	return fil_open_file(iter, device, dev_id, buf_id, file, flags, fd, size);
}

int
fil_file_submit(struct fil_iter *iter)
{
	struct timespec start, end;
#ifdef FIL_CUDA_ENABLED
	CUfileError_t status;
	CUfileDescr_t descr;
	CUfileHandle_t fh;
	void *dfh;
#endif
	uint32_t blksize;
	uint64_t nbytes, size = 0;
	void *buffer, *dst;
	char *path;
	int fd, flags;
	ssize_t err, bytes_read;
	bool is_cufile = iter->type == FIL_CUFILE;
	bool is_opends = iter->type == FIL_OPENDS;
	flags = O_RDONLY;
	if (is_cufile || !iter->opts->buffered) {
		flags |= O_DIRECT;
	}

	for (uint32_t i = 0; i < iter->opts->batch_size; i++) {
		clock_gettime(CLOCK_MONOTONIC_RAW, &start);
		struct fil_dev *device = iter->devs[i % iter->n_devs];

		err = fil_open_next(iter, i, flags, &buffer, &fd, &size);
		if (err) {
			return err;
		}
		path = device->file_io->path;
		dst = iter->opts->copy_to_gpu ? device->file_io->buffer : buffer;
		blksize = device->fs_blksize;

		nbytes = size;
		if (!is_cufile && !is_opends && !iter->opts->buffered) {
			// POSIX O_DIRECT requires aligned nbytes
			nbytes = (1 + ((size - 1) / blksize)) * blksize;
		}

#ifdef FIL_CUDA_ENABLED
		if (is_cufile) {
			memset(&descr, 0, sizeof(CUfileDescr_t));
			descr.handle.fd = fd;
			descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
			status = cuFileHandleRegister(&fh, &descr);
			if (status.err != CU_FILE_SUCCESS) {
				fprintf(stderr, "Could not register file, err: %d\n", status.err);
				close(fd);
				return status.err;
			}
		} else if (is_opends) {
			err = fil_opends_file_register(fd, &dfh);
			if (err) {
				close(fd);
				return err;
			}
		}
#endif

		clock_gettime(CLOCK_MONOTONIC_RAW, &end);
		iter->stats->prep_time += ELAPSED(start, end);

		clock_gettime(CLOCK_MONOTONIC_RAW, &start);
		bytes_read = 0;
#ifdef FIL_CUDA_ENABLED
		if (is_cufile) {

			bytes_read = cuFileRead(fh, buffer, nbytes, 0, 0);
			if (bytes_read < 0) {
				err = bytes_read;
				fprintf(stderr, "Could not read %s, err: %ld\n", path, err);
				return err;
			}
			if ((uint64_t)bytes_read != nbytes) {
				fprintf(stderr,
					"Could not read entire file %s, expected: %lu, actual: "
					"%ld\n",
					path, size, bytes_read);
				return EIO;
			}
			cuFileHandleDeregister(fh);
		} else if (is_opends) {
			err = fil_opends_file_read(dfh, buffer, nbytes, path);
			if (err) {
				return err;
			}
		} else
#endif
		{
			do {
				err = read(fd, (char *)dst + bytes_read, nbytes - bytes_read);
				if (err == -1) {
					err = errno;
					fprintf(stderr, "Could not read %s, err: %ld\n", path,
						err);
					return err;
				}
				if (err == 0) {
					fprintf(stderr,
						"Could not read entire file %s, expected: %lu, "
						"actual: %ld\n",
						path, size, bytes_read);
					return EIO;
				}
				bytes_read += err;
			} while ((uint64_t)bytes_read != size);

#ifdef FIL_CUDA_ENABLED
			if (iter->opts->copy_to_gpu) {
				err = cudaMemcpy(buffer, dst, size, cudaMemcpyHostToDevice);
				if (err) {
					fprintf(stderr,
						"Could not copy data to GPU memory, err: %ld\n",
						err);
					return err;
				}
			}
#endif
		}
		clock_gettime(CLOCK_MONOTONIC_RAW, &end);
		iter->stats->io_time += ELAPSED(start, end);
		close(fd);
	}
	return 0;
}

#ifdef FIL_CUDA_ENABLED
int
fil_cufile_stream_submit(struct fil_iter *iter)
{
	struct timespec start, end;
	struct fil_cufile_io *cufile_io;
	CUfileError_t status;
	uint64_t size;
	void *buffer;
	int fd, err = 0;
	off_t offset = 0;

	cufile_io = iter->cufile_io;
	clock_gettime(CLOCK_MONOTONIC_RAW, &start);
	for (uint32_t i = 0; i < iter->opts->batch_size; i++) {
		err = fil_open_next(iter, i, O_RDONLY | O_DIRECT, &buffer, &fd, &size);
		if (err) {
			return err;
		}

		memset(&cufile_io->descr[i], 0, sizeof(CUfileDescr_t));
		cufile_io->descr[i].handle.fd = fd;
		cufile_io->descr[i].type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
		status = cuFileHandleRegister(&cufile_io->handle[i], &cufile_io->descr[i]);
		if (status.err != CU_FILE_SUCCESS) {
			fprintf(stderr, "Could not register file, err: %d\n", status.err);
			close(fd);
			return status.err;
		}
		cufile_io->expected[i] = size;
		cufile_io->actual[i] = 0;

		status = cuFileReadAsync(cufile_io->handle[i], buffer, &cufile_io->expected[i],
					 &offset, &offset, &cufile_io->actual[i],
					 cufile_io->streams[i]);
		if (status.err != CU_FILE_SUCCESS) {
			fprintf(stderr, "cuFileReadAsync failed, err: %d\n", status.err);
			err = status.err;
			goto teardown;
		}
	}

	clock_gettime(CLOCK_MONOTONIC_RAW, &end);
	iter->stats->prep_time += ELAPSED(start, end);

	clock_gettime(CLOCK_MONOTONIC_RAW, &start);
	for (uint32_t i = 0; i < iter->opts->batch_size; i++) {
		err = cudaStreamSynchronize(cufile_io->streams[i]);
		if (err) {
			fprintf(stderr, "Could not synchronize CUDA Stream, err: %d\n", err);
			goto teardown;
		}
		if (cufile_io->actual[i] < 0) {
			err = cufile_io->actual[i];
			fprintf(stderr, "Reading failed, err: %d\n", err);
			goto teardown;
		}
		if ((size_t)cufile_io->actual[i] != cufile_io->expected[i]) {
			fprintf(stderr, "Could not read entire file, expected: %lu, actual: %lu\n",
				cufile_io->expected[i], cufile_io->actual[i]);
			err = EIO;
			goto teardown;
		}
	}
	clock_gettime(CLOCK_MONOTONIC_RAW, &end);
	iter->stats->io_time += ELAPSED(start, end);

teardown:
	for (uint32_t i = 0; i < iter->opts->batch_size; i++) {
		fd = cufile_io->descr[i].handle.fd;
		cuFileHandleDeregister(cufile_io->handle[i]);
		close(fd);
	}
	return err;
}
#else
int
fil_cufile_stream_submit(struct fil_iter *FIL_UNUSED(iter))
{
	return ENOTSUP;
}
#endif
