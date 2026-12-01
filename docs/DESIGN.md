# seventy design

seventy is an inference engine for one model family on one GPU generation: the Qwen3.8 models on NVIDIA
V100 (sm_70) GPUs. Every part is chosen for that pair. This document is the reference for the code layout, the
numerics, the memory model, and the milestones.

## Scope of version 1

| Area | Version 1 |
|---|---|
| Architecture | `Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`): Qwen3.8-27B and the dense Qwen3.8 distills. Gated DeltaNet layers plus gated full-attention layers, and the vision tower. Since version 1.2.0 also the mixture-of-experts architectures of Qwen3.8 (see [MOE.md](MOE.md)). |
| Weights | NVFP4 (`compressed-tensors`, format `nvfp4-pack-quantized`, used weight-only) and BF16 (computed in FP16). |
| Speculative decoding | DFlash2 drafters (`DFlash2DraftModel`), or the MTP layer of the model (`--draft-model mtp`). |
| GPUs | V100 16 GB and 32 GB; 1, 2, 3 or 4 GPUs in tensor parallel; any set of GPU ids; NVLink or PCIe. Without peer-to-peer access between all GPUs, every all-reduce uses NCCL (identical requests in one batch can then differ at a near-tie). The engine also checks at start that peer writes arrive: if they do not on a host that reports peer access, every all-reduce uses NCCL without peer-to-peer transfers. The waits of the peer-to-peer all-reduce end after 30 s: the engine then stops with an error instead of a hang. |
| API | OpenAI-compatible HTTP: chat completions (streaming, tools, thinking on or off, images), completions with logprobs and prompt logprobs, tokenize, models, Prometheus metrics. |
| Control panel | Startup screen, GPU picker, memory plan, live dashboard with history, model downloads, engine log, crash reports, automatic restart, API key. |

Other architectures (for example a Qwen4 that changes the layer structure, or a mixture-of-experts model) are
added as new model modules. The engine core does not assume one architecture.

## Stack

- Python 3.12 and PyTorch 2.10 built for CUDA 12.9 (`https://download.pytorch.org/whl/cu129`). CUDA 12.9 is
  the last toolkit that compiles for sm_70, and driver branch 580 is the last driver branch for Volta. The pin is
  a property of the hardware, not a choice that can float.
- Our kernels are CUDA C++ in `csrc/`. They build into one shared library, `libseventy_kernels.so`, with a C ABI.
  Python loads it with `ctypes` and passes device pointers and the current stream. The library does not link
  against PyTorch or Python, so one wheel (`py3-none-manylinux_2_28_x86_64`) works with any Python 3.12 build of
  the pinned PyTorch. It links the shared CUDA runtime (`libcudart.so.12`) that PyTorch installs, and needs
  glibc 2.28 or later, the same as PyTorch.
- The wheel pins PyTorch (`torch==2.10.0+cu129`) and each other dependency to the version that the release was
  tested with.
- No Triton, no TileLang, no `torch.compile`. Decode and verify steps run as CUDA graphs. This removes compile
  caches and the minutes they add to a cold start.
- A speculative step has a CUDA graph for each batch size up to 8 sequences (64 rows). Each sequence verifies the
  whole drafter block until the step has 32 rows. With more sequences, each sequence verifies fewer drafts (32 rows
  divided by the sequences, at least 4 rows), because the verify GEMMs cost about as much as the rows they compute
  and late drafts are seldom accepted.
- PyTorch provides tensors, the caching allocator, cuBLAS (dense FP16 GEMMs), NCCL (`torch.distributed`), and
  CUDA graphs.

## Code layout

| Path | Contents |
|---|---|
| `csrc/` | CUDA kernels and the C ABI (`seventy.h`). |
| `seventy/config.py` | Model configuration: parse, check, derive sizes. |
| `seventy/checkpoint.py` | safetensors index, tensor lookup, slices for tensor parallel. |
| `seventy/split.py` | How tensor parallel divides heads, the MLP and the vocabulary over the GPUs, also when they do not divide evenly. |
| `seventy/nvfp4.py` | The NVFP4 format: unpack, dequantize, and the layout our GEMM kernels read. |
| `seventy/ops/` | One Python function per operation. Each has a PyTorch reference implementation (`reference.py`) and a kernel path. CPU tensors always use the reference. |
| `seventy/model/` | Model definitions: the text models (`qwen3_5.py`, `qwen4_exp.py`), the mixture-of-experts MLP, the vision tower, the DFlash2 drafter, the MTP drafters. |
| `seventy/engine/` | Scheduler, KV and state cache, model runner, sampler, speculative decoding, workers. |
| `seventy/api/` | HTTP server, chat template, tool-call and reasoning parsers. |
| `seventy/panel/` | Control panel server and web UI. |
| `tests/` | Unit tests (CPU), kernel tests (GPU, small memory), model tests (slow). |
| `bench/` | Benchmarks and serving replays. |

## Processes

```
panel (no GPU)  ──starts, watches──>  engine: one process per GPU (rank 0 schedules)
                                          ^
API server process ──requests/tokens──────┘
```

- The panel never touches a GPU. It starts the engine, reads its metrics, writes crash reports, and restarts it
  with the last good settings.
- The engine runs one process per GPU. Rank 0 owns the scheduler and sends each step's plan to the other ranks.
  All ranks run the same model step on their weight shards.
- Counts that divide evenly over the GPUs split evenly. On 3 GPUs (`seventy/split.py`), the MLP and the vocabulary
  split into parts of whole 64-column units, and grouped heads split by query head: each GPU keeps the KV heads
  that its query heads use and computes all query heads of those KV heads, but adds only its own query heads to the
  output. For the 27B model, each of the 3 GPUs keeps 2 of the 4 KV heads, and the two middle KV heads are on two
  GPUs. Gated DeltaNet value and key heads split in the same way (each GPU keeps 6 of the 16 key heads and computes
  18 of the 48 value heads). The kernels see the usual uniform groups. Uneven splits are allowed on up to 4 GPUs;
  on 8 GPUs every count must divide evenly.
- The API server is a separate process, so tokenizing, detokenizing and parsing never delay a GPU step.

## Control panel

`seventy panel` (default 127.0.0.1:8270) does not load PyTorch, so it runs while the engine is stopped.

- Home folder: `$XDG_STATE_HOME/seventy` (else `~/.local/state/seventy`, or `--home`), mode 700. It holds the
  settings, one run folder per start (`runs/<time>/`, with the settings and the engine log), error reports,
  the measured memory profiles and the dashboard history (`history.sqlite`, 10-second averages, 30 days).
- Start: the planner predicts the KV cache size with the engine's own memory model (`seventy/memory.py`); after
  a start it uses what the engine measured with the same model, drafter, GPU count, GPU memory size and KV format.
  Before a first start, a probe (`seventy/probe.py`, about 15 to 60 seconds on one GPU, while no engine runs)
  builds the first layers up to one of each kind, the embeddings, the output head, the vision tower and the MTP
  layer with the engine's loader, as GPU 0 of the selected count, and measures them; the planner scales the result
  to all layers and to the share of experts in host memory (`memory.probe_weights`). This is how llama.cpp sizes its
  buffers too: a dry run of the real loader.
  On GPUs with different memory sizes, every GPU gets the KV cache of the smallest GPU (a warning, not an error).
  The engine prints `seventy-stage:` lines; the panel shows them.
- Stop: SIGINT to the API process; the API process stops the engine process, which stops the tensor-parallel
  workers (they ignore SIGINT, so all ranks tear down together). SIGKILL to the whole session after 60 s.
- Crash: an exit nobody asked for, a dead tensor-parallel worker (the engine ends itself), or 8 failed health
  checks. The panel kills what is left of the session, writes a report and, if allowed, starts the last good
  settings again (3 times in 10 minutes at most).
- Access: on an address other than loopback, every `/api/` request needs the UI token (`ui_token` in the home);
  the panel prints the URL with the token. The engine's API key goes to the engine in its environment, never
  on the command line.
- Downloads use the endpoint in the panel settings, or `HF_ENDPOINT`, or the public Hub.
- Before a download, the panel reads `config.json`, the file list and, for the MTP layer, the safetensors index of the repository, and applies the checks of a local folder (`seventy.config`, the kernel head sizes, the split over 1, 2, 3, 4 and 8 GPUs). It estimates the GPU counts of the machine whose memory holds the weights with the memory model of the plan. A download of a checkpoint that fails the checks starts only on request (**Download anyway**). Compatible means that the checkpoint passes the checks; the README lists the tested models.

## Numerics

| Quantity | Format |
|---|---|
| Activations, residual stream | FP16 |
| Norms, softmax, rotary, gates, logits | FP32 math |
| NVFP4 weights | packed E2M1, FP8 E4M3 group scales (16 values per group), one FP32 global scale per tensor; dequantized to FP16 inside the GEMM |
| BF16 weights | converted to FP16 at load |
| Norm weights | FP32, with the `1 + w` offset of zero-centered norms folded in at load |
| Gated DeltaNet state | FP32 |
| KV cache (attention layers) | INT8 with one FP32 scale per token and head (default), or FP16 |
| Vision tower | FP16 weights and GEMM inputs, FP32 residual stream (an outlier channel reaches about 7600) |

## Images and videos

- The API process fetches (`data:` or `http(s):` URLs only), decodes and resizes each image: the checkpoint's
  `preprocessor_config.json` limits, antialiased bicubic on the uint8 image (the same operation as the reference
  processor, which the tests check pixel for pixel). `--max-image-pixels` sets a lower limit.
- The chat template's one image pad token per image becomes one pad per 2 x 2 patch block. Rotary positions follow
  the multimodal rules (`seventy/multimodal.py`); every token after the last image has position index + delta.
- The engine encodes an image on every rank just before the first prefill chunk that reaches its tokens, and
  drops the embeddings when prefill has passed them. The vision tower is split over the tensor-parallel ranks.
- The prefix cache matches image tokens by a digest of the resized pixels.
- Videos (`video_url` parts, one per request by default): OpenCV decodes the frames, which are sampled at 2 per
  second (4 to 768) and resized together (`video_preprocessor_config.json`). Each pair of frames is one group: a
  "<t seconds>" timestamp, then its own vision block in the prompt; the vision tower encodes a group like an image
  whose two temporal frames differ.

## Memory model

The planner and the engine use one memory model. Per GPU:

`weights (shard) + workspace + CUDA graph pools + per-request state x requests + KV bytes per token x tokens`

- Weights: what the probe measures (above). Without a probe, the checkpoint files divided over the GPUs; with
  tied embeddings (`tie_word_embeddings`), the engine also keeps its own FP16 copy of the output head (the rank's
  vocab rows), which the files do not hold. The file sizes can be far from the GPU memory: Flash-Next on 4 GPUs
  takes 19.2 GiB per GPU, not the 17.1 GiB of its files, because its hyper-connections, router, indexer and MTP
  layer are on every GPU, its attention keeps the query weights in FP16, and the checkpoint compresses the
  NVFP4 scales of its experts.
- Per-request state: Gated DeltaNet state and convolution state for each linear-attention layer, plus the
  drafter state. This is independent of context length.
- KV bytes per token: for each full-attention layer, K and V for the local KV heads, plus scales. When KV heads
  do not split evenly, the GPU with the most KV heads sets the size for all GPUs. The MTP drafter
  adds one more attention layer (its own keys and values) and has no per-request state.
- The engine measures the real peak of each piece at startup and stores it, so the panel can show what fits
  before it starts the engine.

## Correctness

- Every kernel has a PyTorch reference in `seventy/ops/reference.py`. Kernel tests compare against it on small
  shapes that use little GPU memory.
- Model tests compare the full model against the `transformers` implementation (test dependency only) on the
  CPU, and against the output of a known-good server.
- Exactness proofs use one stream, where the engine is deterministic. With more streams, compare against a rerun
  of the same settings.
- Speed claims come from step timings in the real server, never from microbenchmarks alone.

## Milestones of version 1

1. Repository, build, wheel, test harness, configuration and checkpoint reading.
2. Correct output of the text model on one GPU, without CUDA graphs, checked against the reference.
3. Kernels: NVFP4 GEMMs for every batch size, Gated DeltaNet prefill and decode, paged attention with INT8 KV,
   norms, rotary, convolution.
4. Tensor parallel on 2 and 4 GPUs, CUDA graphs, continuous batching, prefix cache with state snapshots.
5. DFlash2 drafting and verification, sparse sampling.
6. HTTP API, parsers, vision, metrics, then the control panel.
7. Side-by-side comparison with a known-good server: decode at 1 to 8 streams near 100K context, replay
   throughput, time to first token, draft acceptance, API features, vision.
8. Release: wheel with precompiled kernels on a GitHub release.

A small slowdown of one part against the comparison server is acceptable for version 1. If a part is within a few
percent and more gain needs a long effort, the work moves to the next part and comes back in a later round.
