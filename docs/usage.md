# Usage

## Create a Hydrus API key

1. In Hydrus, open **Manage Services → Client API** and enable the [Client API service](https://hydrusnetwork.github.io/hydrus/client_api.html#enabling_the_api).
2. Create a client API key with **permits everything** enabled. Do not set blacklist or whitelist filters for the key.
3. Copy the key when Hydrus displays it. It is a long hexadecimal string, and HVD needs this key to connect.

## Connect HVD to Hydrus

By default, HVD connects to `http://localhost:45869`. Set a different address with `--api-url`. If you use HTTPS, enable **use https** in the Hydrus Client API settings and use an `https://` URL in HVD. Certificate verification is disabled by default; for the CLI, pass `--verify-cert` with the certificate path to enable verification. In the GUI, set `REQUESTS_CA_BUNDLE` to the certificate path.

If HVD runs inside [WSL](https://learn.microsoft.com/en-us/windows/wsl/) and Hydrus runs on Windows, enable **allow non-local connections** in Hydrus' Client API settings and use the appropriate Windows host address.

## Run HVD

On Windows, launch `hydrusvideodeduplicator-windows-x86_64.exe`. On Linux or macOS, run:

```sh
python -m hydrusvideodeduplicator
```

Enter the copied API key when prompted. You can also provide it with `--api-key`.

To launch the GUI, add `--gui` and install the GUI dependencies. See all command-line options with `--help`.

HVD saves hashing progress to its database and continues from that progress on later runs. You can interrupt processing with `Ctrl+C` and resume later. This is useful when the first hashing pass would take a long time.

## Convert an existing database

Run this command to examine `videohashes.sqlite` and convert a legacy database to the current EFI schema:

```sh
python -m hydrusvideodeduplicator --db-convert --dedup-database-dir "path/to/database-folder"
```

Conversion runs offline and exits when finished. HVD checks the stored application version and EFI schema markers. Unmarked databases, including older databases already used with EFI, follow the legacy conversion path.

Normal CLI and GUI startup check these markers before connecting to Hydrus. Close the GUI and run `--db-convert` when conversion is required. Conversion is the supported upgrade path for legacy databases. `--test-run new` can start a fresh disposable database without converting the live database.

The original database and its SQLite companion files move into `db_backup/<timestamp-id>/` inside the database folder. Existing EFI search-state files move into the same backup. HVD upgrades a working copy and creates a validated EFI `videohashes.sqlite` containing the cached hashes and pending hash queue. Videos retain their existing hashes. The next search starts fresh EFI coverage.

Running the command again verifies a current EFI database. Conversion failures restore the original files. An interrupted file move is recovered on the next `--db-convert` invocation.

## Reset EFI searches

EFI tracks query coverage by similarity threshold and retains acknowledged Hydrus submissions. Changing the threshold does not require a reset. Adding videos makes EFI compare existing cached videos against the new hashes.

The GUI provides two reset controls:

| Control | Effect |
| --- | --- |
| Reset search progress | Clears completed-query coverage. Keeps cached hashes, pending matches, and acknowledged submissions, so previously submitted pairs are not sent again. |
| Reset Hydrus potential duplicates | Resets potential pairs for eligible videos in Hydrus. After success, clears local query coverage, pending matches, and submission history so a later search can submit those pairs again. Keeps cached hashes. |

Both controls hold the database operation lock. A busy database prevents the reset before API calls or state changes. If a Hydrus request fails, local state is retained.

The CLI option `--clear-search-cache` keeps its full-reset behavior: it clears EFI query coverage, pending matches, and submission history before continuing the run. Use it after manually resetting potential duplicates in Hydrus when you want pairs submitted again. It keeps cached hashes and does not reset pairs in Hydrus itself. It cannot be combined with `--test-run`.

## NVIDIA hardware decode

Set `HVD_NVDEC=1` in the environment or in HVD's `.env` file to try NVDEC when hashing new videos. This requires an NVIDIA GPU and PyAV 18.1.1 or newer built with CUDA decode support. If you are using an older PyAV version, upgrade it in HVD's Python environment to enable NVDEC. HVD retries with software decode if NVDEC cannot decode a video. Only sampled frames are downloaded for the existing CPU resize and RGB conversion. NVDEC can reduce CPU use, with throughput varying by video and machine.

Use `--diagnostic-mode --trace` to check `decode_backend` and `nvdec_fallback_reason` in the `video_hash_frame_stats` event.

For the experimental GPU resident path, also set `HVD_NVDEC_GPU_RESIDENT=1`. This path requires PyAV with the public `VideoFrame.chroma_location` property, verified with PyAV 19.0.2 on Python 3.12. Older PyAV installations use software decode when this path is requested through the environment. NVDEC surfaces stay on device through point resizing, YUV-to-RGB-to-luminance conversion, the Jarosz filter, quality scoring, DCT, and hash quantization. Each selected frame returns only its 32-byte hash and 4-byte quality score. The CPU still handles file access, demuxing, timestamp selection, and combining the frame hashes.

This path currently accepts progressive 8-bit YUV 4:2:0, even dimensions, and BT.601 or BT.709 color matrices. HVD queries device 0's NVDEC capabilities before decoding and routes incompatible streams through software decode. If a stream changes to an unsupported format during decoding, HVD restarts the file through software decode. Setting `use_nvdec=True` in the Python API requires the requested path and raises on failure.

GPU color conversion uses libswscale-compatible integer arithmetic and honors each frame's chroma sample location. The earlier conversion caused differences of 0–4 bits per frame hash. After correction, all 35 sampled frames across three H.264/HEVC clips matched exactly. Resized RGB also matched byte for byte in 112 synthetic cases covering four sizes, seven chroma locations, BT.601/709, and full/limited range. These checks establish parity for the tested inputs and PyAV/FFmpeg build. Keep the path experimental pending representative library validation. Trace events set `gpu_resident=true` when this path completed. The switch applies to newly hashed videos.

## Select videos with a Hydrus query

Use `--query` to choose which videos HVD processes. The query uses Hydrus tag syntax. For example, to select videos tagged `character:batman`:

```sh
python -m hydrusvideodeduplicator --query "character:batman"
```

You can combine the query with other options, such as an alternate API address:

```sh
python -m hydrusvideodeduplicator --api-url "http://localhost:45869" --query "character:batman"
```

## Test runs and stage controls

Normal runs submit duplicate relationships by default. Test runs default to **not** submitting them and save discovered pairs as JSON. Test-run reports and diagnostic logs default to `<DEDUP_DATABASE_DIR>/logs`; use `--log-path` to choose another output directory.

| Option | Database behavior |
| --- | --- |
| `--test-run new` | Start with a fresh `test-videohashes.sqlite` database. |
| `--test-run temp` | Replace `test-videohashes.sqlite` with a disposable copy of the existing `videohashes.sqlite`, then continue from its progress. |
| `--test-run save` | Use `videohashes.sqlite` and preserve progress made during the run. |

To allow a test run to submit duplicate relationships, explicitly add `--submit-results true`. Add `--submit-results false` to disable submissions during a normal run too. HVD prints whether results will be submitted before processing.

EFI query progress is checkpointed after 32 collections or 1 second since the last checkpoint, whichever comes first. Set `--efi-progress-batch-size` to change the collection limit and `--batch-interval-seconds` to change the time interval. The timer is checked after a collection finishes, so one long collection can delay its checkpoint. If interrupted, HVD may repeat completed queries since the last checkpoint, but their results remain safe to recompute.

Use `--skip search` to hash selected videos and stop before EFI index construction and duplicate search. Use `--skip hash` to search using hashes already stored in the database, without hashing new videos.

Add `--diagnostic-mode` to write phase logs and resource samples. See the [diagnostics guide](./diagnostics.md) for details.

## File access and prefetch

When the Hydrus API address is a loopback address, HVD prefers the local file path returned by Hydrus. If the path is unavailable, it falls back to downloading the file through the API. HVD retries opening a local path for up to two seconds by default before falling back; set `HVD_NAS_GRACE_SECONDS` to change that delay.

Network-share paths are used only when their exact share root is trusted. Set `HVD_TRUSTED_UNC_SHARE` to that root, for example `\\server\share`.

HVD reads trusted local-path files directly during decoding; it does not copy the full compressed file into an HVD prefetch buffer. When local-path access is unavailable, known-size HTTP inputs may be prefetched by one background worker while current videos are hashed. HTTP prefetch is bounded by both the input-buffer byte cap and a file-count cap of twice the number of active file-processing workers; the count cap follows changes in active worker count. Set `HVD_INPUT_BUFFER_MIB` in the environment or `.env` file to choose a saved input-buffer cap in MiB; `0` disables HTTP prefetch while keeping local-path access. Without a saved cap, HVD uses 25% of installed RAM when that much RAM is currently available. If RAM information cannot be read, or currently available RAM is below that threshold, HVD uses a 768 MiB fallback cap. Video decoding and other process memory are outside this input-buffer limit.

See the [FAQ](./faq.md) for more help.
