# CPU and GPU Decode Balance Experiment

This branch adds an opt-in experiment that assigns complete files to one of two decode workers while keeping perceptual hashing on CUDA.

The experiment's success target is a representative-set `Total (s)` below 2500, with all 2048 files accounted for and CPU/GPU hash parity maintained.

## Work assignment

1. HVD places eligible file hashes into one FIFO queue.
2. One software decode worker and one NVDEC worker compete for the next file. A worker keeps ownership through decode and hashing; frames from separate files are not mixed.
3. The NVDEC worker probes the stream before decoding. If the codec, pixel format, dimensions, color metadata, or device capabilities are unsupported, it transfers the loaded input to a CPU-only queue. The software worker decodes it without attempting NVDEC.
4. NVDEC files keep decoded NV12 frames on the GPU through CUDA preprocessing and hashing. Software-decoded frames are resized by the existing software path and sent to the existing batched CUDA hashing path.
5. If NVDEC fails after preflight, the whole file is retried with software decode. Partial NVDEC hashes are discarded.
6. Workers return per-file results to the main thread. The main thread alone writes hashes to SQLite, updates progress, and handles failure counts.

The default sequential one-second sampling behavior is retained. This experiment does not enable grouped seeks or change sampling intervals.

## Enable for a run

Set all three environment variables in the PowerShell session used to launch HVD:

```powershell
$env:HVD_CPU_GPU_DECODE_BALANCE = "1"
$env:HVD_NVDEC = "1"
$env:HVD_NVDEC_GPU_RESIDENT = "1"
$env:HVD_INPUT_BUFFER_MIB = "4608"
```

Unset `HVD_CPU_GPU_DECODE_BALANCE` or set it to `0` to use the ordinary single-worker path. Decode balancing refuses to start unless both NVDEC settings are enabled. Software decode jobs explicitly require CUDA hashing; they do not silently switch the experiment to CPU hashing if CUDA is unavailable.

## Diagnostics

Detailed traces include `decode_balance_route` events identifying NVDEC assignment, CPU-worker claims, and NVDEC-incompatible streams. `decode_balance_nvdec_retry` records runtime NVDEC failures that caused a whole-file software retry. The existing per-file frame statistics retain the decode backend and fallback details.

`HVD_INPUT_BUFFER_MIB` is the combined host-memory budget for compressed inputs held by both workers. File sizes are read from Hydrus metadata; a file larger than the budget is processed alone, while smaller files can overlap when their combined sizes fit. The default is 768 MiB. Set it to 4608 MiB for the representative set, whose largest known file is about 4.2 GB. This budget does not include decoder surfaces or other process memory, so monitor host memory as well as total elapsed time, CPU utilization, CUDA utilization, and NVDEC utilization.
