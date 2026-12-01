# CPU and GPU Decode Balance Experiment

This branch adds an opt-in experiment that assigns complete files to one of two decode workers while keeping perceptual hashing on CUDA.

The experiment's success target is a representative-set `Total (s)` below 2000, with all 2048 files accounted for and CPU/GPU hash parity maintained.

## Work assignment

1. HVD places eligible file hashes into one FIFO queue.
2. One NVDEC worker and one or more software decode workers compete for the next file. A worker keeps ownership through decode and hashing; frames from separate files are not mixed. `HVD_CPU_DECODE_WORKERS` selects one to four software workers and defaults to one.
3. The NVDEC worker probes the stream before decoding. H.264 streams up to 1080p follow the CPU preference rule. Other streams that fail codec, pixel-format, dimension, color-metadata, or device-capability checks are also transferred to the CPU-only queue. The software worker decodes these files without attempting NVDEC.
4. NVDEC files keep decoded NV12 frames on the GPU through CUDA preprocessing and hashing. Software-decoded frames are resized by the existing software path and sent to the existing batched CUDA hashing path.
5. If NVDEC fails after preflight, the whole file is retried with software decode. Partial NVDEC hashes are discarded.
6. Workers return per-file results to the main thread. The main thread alone writes hashes to SQLite, updates progress, and handles failure counts.

The default sequential one-second sampling behavior is retained. This experiment does not enable grouped seeks or change sampling intervals.

## Codec-aware route preference

Compatibility remains the first routing check: streams that cannot use the GPU-resident NVDEC path go to software decode. Among compatible streams, H.264 at or below 1920×1080 is assigned to software decode as a performance-policy rule, following the synthetic H.264 1080p A/B where software decode completed the hash sooner. MPEG-4 Part 2 is also assigned to software decode until GPU-resident hash parity is restored: the format-coverage run had nine mismatches, all on MPEG-4 files, and an isolated fixture reproduced small per-frame hash differences with matching frame and sample counts. Other compatible streams remain eligible for NVDEC. Route diagnostics record codec, dimensions, and pixel format so representative runs can evaluate the policy by profile.

## Enable for a run

Set these environment variables in the PowerShell session used to launch HVD:

```powershell
$env:HVD_CPU_GPU_DECODE_BALANCE = "1"
$env:HVD_NVDEC = "1"
$env:HVD_NVDEC_GPU_RESIDENT = "1"
$env:HVD_INPUT_BUFFER_MIB = "4608"
# Optional experiment: set to 2 to run two CPU decoders alongside NVDEC.
$env:HVD_CPU_DECODE_WORKERS = "1"
```

Unset `HVD_CPU_GPU_DECODE_BALANCE` or set it to `0` to use the ordinary single-worker path. Decode balancing refuses to start unless both NVDEC settings are enabled. Software decode jobs explicitly require CUDA hashing; they do not silently switch the experiment to CPU hashing if CUDA is unavailable.

## Diagnostics

Detailed traces include `decode_balance_route` events identifying NVDEC assignment, CPU-worker claims, and NVDEC-incompatible streams. `decode_balance_result_ready` records whether hashing succeeded and includes the failure type/message when it did not. `decode_balance_nvdec_retry` records runtime NVDEC failures that caused a whole-file software retry. `decode_balance_input_reservation` reports whether an input used a local path or an HTTP byte buffer, its size reservation, and any time waiting for the byte budget. The existing per-file frame statistics retain the decode backend and fallback details.

`HVD_INPUT_BUFFER_MIB` is the host-memory budget for compressed input bytes. Local-path files are opened directly by PyAV and are never copied into an HVD prefetch buffer. In the balanced CPU/NVDEC path, known-size HTTP files within the cap may be prefetched into memory while active workers decode and hash. HTTP prefetch is bounded by the byte cap and a file-count cap of twice the active file-processing workers; that count adjusts to the number of active workers. Reservations include HTTP buffers being fetched, queued, or processed. HTTP files larger than the cap bypass prefetch and go directly to a worker, using the existing one-large-file-at-a-time exception. Setting the cap to `0` disables HTTP prefetch while retaining direct local-path access. Without a saved cap, HVD uses 25% of installed RAM if that amount is currently available, otherwise it uses a 768 MiB fallback; unreadable RAM information also selects the fallback. The budget does not include decoder surfaces, OS file cache, or other process memory, so monitor host memory as well as total elapsed time, CPU utilization, CUDA utilization, and NVDEC utilization. `decode_balance_input_prefetch` diagnostics record whether an input was prefetched over HTTP, read directly from a local path, or sent directly to a worker, plus its size, buffer count, and cap.

## Deferred experiment: bounded NVDEC frame batches

The current GPU-resident NVDEC path hashes each sampled NV12 frame as it is yielded by the decoder. Each frame makes its own native CUDA call, kernel launches, and hash-result copy back to the CPU. The software-decode path already submits CUDA work in batches of 16 RGB frames.

After the representative end-to-end baseline is established, compare NVDEC batch sizes of 1, 4, 8, and 16 sampled frames. Flush each bounded batch as it fills; do not retain every sampled frame until file EOF. Retaining decoder surfaces can constrain NVDEC's output pool and reduce decode throughput, so include peak memory and NVDEC utilization in the comparison. Require all expected per-file results and exact hash parity, and compare total elapsed time, decode/hash time, CUDA and NVDEC utilization, and peak memory. Keep the current one-frame path as the control.
