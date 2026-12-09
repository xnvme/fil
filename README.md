# FIL: File Iterator Library

FIL is a library for iterating batch-wise over the files of a mounted file system,
reading them directly from NVMe devices. It supports multiple backends for CPU and
GPU workloads, enabling high-throughput data loading for deep learning and HPC use
cases.

## Dependencies

Each version below is the oldest fil builds against.

- [xNVMe](https://xnvme.io/) 0.8.0, with `homi` and `qublk` for the `aisio` and `opends`
  backends
- [xal](https://github.com/xnvme/xal) 0.5.0, for the `aisio` backends
- CUDA with cuFile, optional: without it the `aisio-gpu`, `cufile` and `opends` backends
  and `--copy-to-gpu` are not built, and the others are. The `cuda` build option
  (`auto`, `enabled`, `disabled`) chooses.
- [OpenDS](https://github.com/xnvme/opends) 0.5.0 or later, optional and needing CUDA:
  without its `opends_aisio` library the `opends` backends are not built, and the others
  are. The `opends` build option (`auto`, `enabled`, `disabled`) chooses. OpenDS must be
  built against the same xNVMe as fil: one built against an older xNVMe does not link.

## Building

```
make        # configure, build, and install
make clean  # remove build directory
```

A debug build can be configured with `make config-debug` followed by `make build install`.

## How it fits together

The `aisio` and `opends` backends read the files of a mounted file system straight from
the NVMe device:

1. `homi` holds the controller and shares it between processes.
2. `qublk` serves the namespace through `homi` as `/dev/ublkb<N>`, which is mounted.
3. The `aisio` backends map each file's extents with xal, under a read lease, and read
   them over queues of their own from `homi`. The `opends` backends leave both to
   OpenDS, in the same process, and FIL opens no device for them.

The `posix` and `cufile` backends read through the file system and need none of this.

For example, with the controller at `0000:03:00.0`:

```
homi serve 0000:03:00.0 --be upcie --homi-id 1
qublk serve 0000:03:00.0 --be upcie --homi-id 1 --dev-id 1
mount /dev/ublkb1 /mnt/datasets
```

The `homi` host heap (`--host-heap-size`) must hold the buffers of `aisio-cpu`:
`--batch-size` of them, each the size of the largest file.

`aisio-gpu` also keeps the PRP lists of its buffers in GPU memory. A command may start on
any page of a buffer, so the lists are windows of the buffer's page table that overlap,
and they take 1 / (514 - `--iosize` / 4096) of the buffers: under 1 % up to an `--iosize`
of 1.5 MiB, but half the buffers at 2 MiB and as much again as the buffers at 2052 KiB.
An `--iosize` of 8 KiB or less needs no lists.

The `aisio` backends hold each file of a batch under a read lease until its reads are
done, so writers wait for the batch. A file already open for writing fails the batch
after five seconds. A writer the kernel lets through after
`/proc/sys/fs/lease-break-time` has the batch read again. Leases need the files to be
owned by the user running FIL, or `CAP_LEASE`. `--batch-size` must not exceed the number
of files.

A batch holds a descriptor per file. If opening one fails with error 24 (`EMFILE`), raise
the open file limit, for example with `ulimit -n 65536`.

## Directory structure

FIL expects data organized in two levels of subdirectories under a data directory:

```
<data_dir>/class_a/file0
<data_dir>/class_a/file1
<data_dir>/class_b/file2
<data_dir>/class_b/file3
...
```

The subdirectory names are used as class labels. The `data_dir` is an absolute path on
the mounted file system.

## CLI

The `filperf` CLI runs benchmarks and reports throughput metrics. Progress is printed
as CSV every second: elapsed time, batches completed, IOPS, and MiB/s.

```
filperf [<device-uri>] --data-dir <path> [options]
```

### Options

| Option | Default | Description |
|---|---|---|
| `--data-dir <path>` | _(required)_ | Absolute path to the directory containing class subdirectories |
| `--nsid <n>` | `1` | Namespace |
| `--backend <name>` | `aisio-cpu` | I/O backend: `aisio-cpu`, `aisio-gpu`, `aisio-p2p`, `posix`, `cufile`, `cufile-stream`, `opends`, `opends-stream`, `opends-async` |
| `--homi-id <n>` | _(none)_ | Id of the `homi` server holding the device; required for the `aisio` and `opends` backends |
| `--batch-size <n>` | `1` | Number of files per batch |
| `--batches <n>` | `1` | Number of batches to read |
| `--iosize <n>` | `4096` | Number of bytes per I/O, a multiple of the file system block size and at most the device's MDTS and 2052 KiB (`aisio` backends only) |
| `--queue-depth <n>` | `128` | NVMe queue depth (`aisio` backends only) |
| `--gpu-nqueues <n>` | `1` | Number of GPU queues (`aisio-gpu` only) |
| `--warmup <n>` | `0` | Un-timed batches to run before starting the measurement window |
| `--buffered` | off | Disable `O_DIRECT` when using `posix` backend |
| `--copy-to-gpu` | off | Copy each file from host to device memory after reading (`aisio-cpu` and `posix` only) |
| `--summary` | off | Print I/O and dataset statistics after completion |
| `--help` | | Print usage |

`posix`, `cufile` and `opends` need no device uri: `opends` reads the device held by the
`homi` server named by `--homi-id`. `--iosize` and `--queue-depth` do not apply to
`opends`, which is tuned through its own `OPENDS_AISIO_*` environment variables, listed
in the OpenDS README. FIL sets `OPENDS_AISIO_HOMI_ID` itself, and `OPENDS_HOMI_MNT` to
the mount holding `--data-dir`.

### Examples

`aisio-cpu` reads directly from NVMe to CPU memory using xNVMe, through `homi`:

```
filperf 0000:03:00.0 --homi-id 1 --data-dir /mnt/datasets/imagenetish \
  --backend aisio-cpu --batches 10 --batch-size 1024 --summary
```

`posix` and `cufile` read through the mounted file system.
`cufile` additionally requires CUDA with the cuFile library, and `cufile-stream` is the
same backend with every read ordered on a CUDA stream through `cuFileReadAsync`.
Direct NVMe-to-GPU (GPUDirect Storage) transfers need the kernel-side GDS driver
(`nvidia-fs`); without it, cuFile falls back to a compatibility path that stages
through host memory.
For these file-level backends, IOPS equals File/s since each file is a single I/O.

```
filperf --data-dir /mnt/datasets/imagenetish \
  --backend posix --batches 10 --batch-size 1024 --summary
```

`opends` reads into GPU memory through the OpenDS aisio file API, with DMA from NVMe to
the GPU and no kernel in the read path, so `data-dir` must be on the device `homi` holds.
FIL opens each file through the mounted file system to hand OpenDS a handle, and OpenDS
maps its extents under a lease. `opends-stream` is the same backend with every read
ordered on a CUDA stream, and `opends-async` submits the whole batch through the OpenDS
async API and awaits the reads in submission order. As with `cufile`, IOPS equals File/s.

```
filperf --homi-id 1 --data-dir /mnt/datasets/imagenetish \
  --backend opends-async --batches 10 --batch-size 1024 --summary
```

## API

Initialize the iterator with `fil_init()`, call `fil_next()` to retrieve successive
batches, and clean up with `fil_term()`. Each batch is described by a `fil_output`
struct containing buffers, their lengths, and class labels derived from the
subdirectory layout. I/O statistics accumulated across batches are available via
`fil_get_stats()`.

`aisio-gpu`, `aisio-p2p`, and the `cufile` and `opends` backends return buffers in GPU
memory. `aisio-cpu`
and `posix` return host memory unless `copy_to_gpu` is set, and then need no GPU.

See `include/libfil.h` for the full API reference.
