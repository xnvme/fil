#ifndef __FIL_IO_H
#define __FIL_IO_H

#ifdef FIL_CUDA_ENABLED
#include <cuda_runtime.h>
#include <cufile.h>
#endif
#include <limits.h>
#include <stdint.h>

struct xal_inode;
struct xal_extents;

struct fil_file {
	size_t path;    ///< Offset into the device's paths
	uint32_t label; ///< Index of the class directory
};

/// A file of the batch, held under a read lease until its reads are done
struct fil_lease {
	struct fil_file *file;
	struct xal_inode *inode;
	struct xal_extents *extents;
	int fd;
};

struct fil_data {
	uint64_t *order; ///< Positions in the list of files, shuffled each epoch
	uint64_t n_entries;
	uint64_t index;
};

struct fil_file_io {
	char path[PATH_MAX];
	void *buffer;
};

#ifdef FIL_CUDA_ENABLED
struct fil_cufile_io {
	CUfileDescr_t *descr;
	CUfileHandle_t *handle;
	size_t *expected;
	ssize_t *actual;
	cudaStream_t *streams;
};
#endif

/// The PRP page size; xNVMe does not expose CC.MPS, which uPCIe sets to 4 KiB
#define FIL_PRP_PAGE_SIZE 4096UL

/// The most a command can read: PRP1 and one PRP list page, as uPCIe does not chain lists
#define FIL_IOSIZE_MAX ((1 + FIL_PRP_PAGE_SIZE / sizeof(uint64_t)) * FIL_PRP_PAGE_SIZE)

/**
 * A buffer's PRP lists are its page table, in list pages starting 'list_stride'
 * entries apart so that no list crosses a page
 */
struct fil_gpu_io {
	union xnvme_spec_sqe *cmds_host;
	union xnvme_spec_sqe *cmds_dev;
	uint64_t *page_iova;  ///< Device address of each buffer page
	uint64_t *lists;      ///< In device memory; NULL when unused
	uint64_t *list_iova;  ///< Device address of each list page
	uint64_t npages;      ///< Pages per buffer
	uint64_t list_npages; ///< List pages per buffer
	uint64_t list_stride; ///< Entries between list pages
	uint32_t n_cmds;      ///< Capacity of 'cmds_host' and 'cmds_dev'
	uint32_t n_io;
};

struct xnvme_cuda_queue;

void
gpu_io_launch(struct xnvme_cuda_queue **queues_dev, uint32_t n_queues,
	      union xnvme_spec_sqe *cmds_dev, uint32_t n_io, uint32_t queue_depth);

struct xnvme_cmd_ctx;

void
fil_io_cb(struct xnvme_cmd_ctx *ctx, void *cb_arg);

int
fil_cpu_submit(struct fil_iter *iter);

int
fil_gpu_submit(struct fil_iter *iter);

int
fil_file_submit(struct fil_iter *iter);

int
fil_cufile_stream_submit(struct fil_iter *iter);

int
fil_open_next(struct fil_iter *iter, uint32_t i, int flags, void **buffer, int *fd,
	      uint64_t *size);

#endif
