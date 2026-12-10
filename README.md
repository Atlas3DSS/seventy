# seventy

## What We Cannot Say

- `certifies_zero_unknowns: false`.
- **Fork provenance & unverified upstream claims:** `Atlas3DSS/seventy` is a fork of [`Ruleryak/seventy`](https://github.com/Ruleryak/seventy) (Apache-2.0); `seventy` is upstream work, not an Atlas3DSS original project. All non-README code/assets on `main` match upstream commit `8bd113de4f86fe47de17622863c5e8ce8c84b674` (`0` non-README code commits ahead of `8bd113de4f86fe47de17622863c5e8ce8c84b674`); the sole Atlas3DSS addition on `main` is this README-only epistemic header. Atlas3DSS has **not** independently audited the full codebase, reproduced the upstream v1.9.4 speed charts/tables below, or validated the 22 Hugging Face checkpoints listed in the "Tested models" table's `Model` column (20 rows; 23 distinct repositories across the table including `ggml-org/Qwen3.8-Flash-Next-GGUF` referenced in the `Use` column) on `main`.
- **Fork staleness & branch separation:** `Atlas3DSS/seventy:main` is pinned at upstream v1.9.4 (`8bd113de4f86fe47de17622863c5e8ce8c84b674`, 2026-12-06) and does not track subsequent upstream releases (upstream `Ruleryak/seventy:main` had already reached v1.9.7 at `4db0af3c824d1987c79e8edf079a9d123c01b0b5` by 2026-12-08). Atlas3DSS's two-commit patch branch `fix/cgroup-memory-ipc-cleanup` (`62ce576627146a682f5291acaca876c95ca42433`, merged upstream via [`Ruleryak/seventy#1`](https://github.com/Ruleryak/seventy/pull/1) at `622a30d53a4c0b9ef115a25a1d4b3d0cbfc57da8`) is not merged into `Atlas3DSS/seventy:main`. `Atlas3DSS/seventy` publishes no release wheels; the Quickstart install downloads upstream's `Ruleryak/seventy` v1.9.4 wheel.
- **Hardware, build, and platform boundaries:** `CMakeLists.txt` compiles exclusively for `sm_70` (`70-real`, NVIDIA V100) and rejects CUDA Toolkit `>= 13.0`; `pyproject.toml` pins `requires-python = ">=3.12,<3.13"` and `torch==2.10.0+cu129`, and configures a conditional `[[tool.scikit-build.overrides]]` `py3-none-manylinux_2_28_x86_64` wheel tag for Linux `x86_64`. Non-V100 GPUs, non-Linux hosts, CUDA 13 toolkits, and non-NVLink PCIe V100 throughput are unverified here.
- **Benchmark reproducibility boundary:** Upstream speed tables reflect a single 4x Tesla V100-SXM2-32GB NVLink host at 250 W recorded in `bench/results/1.9.4-*.json` (whose metadata pins 2026-12-05 commits `b17ac36`, `536f95f`, `278a2a2`, and `027e9d5`, with `n=4` decode runs per cell and `n=8` prefill runs—`n=4` for Flash-Next 256K—including cold first-sample outliers). Despite the upstream `## Speed` note ("the same code gives the same numbers"), a fixed sampling seed does not establish identical wall-clock tokens/s across different hardware topologies, power limits, thermals, PCIe bandwidth (`--expert-offload`), or driver/CUDA builds, nor does it measure downstream accuracy or quantization quality.
- **Security & API scope:** This repository does not certify multi-tenant isolation, authentication, network exposure safety under `--host 0.0.0.0`, or safety of third-party Hugging Face checkpoints fetched through the control panel.

## What We Can Falsify

| # | Falsifiable statement | Binary kill condition | Status |
|---|---|---|---|
| F1 | Every non-README file on `Atlas3DSS/seventy:main` matches upstream `Ruleryak/seventy` commit `8bd113de4f86fe47de17622863c5e8ce8c84b674` byte-for-byte. | `git diff --name-only 8bd113de4f86fe47de17622863c5e8ce8c84b674..HEAD` outputs any path other than `README.md`. | `not yet falsified` |
| F2 | `pyproject.toml` pins `version = "1.9.4"` and `requires-python = ">=3.12,<3.13"`, and `CMakeLists.txt` sets `CMAKE_CUDA_ARCHITECTURES 70-real` while aborting on `CUDAToolkit_VERSION >= 13.0`. | Inspecting `pyproject.toml` or `CMakeLists.txt` on `main` shows a different version, Python bound, CUDA arch, or missing CUDA `>= 13.0` fatal error. | `not yet falsified` |
| F3 | All 4 documented Qwen architecture names exist as string entries in `ARCHITECTURES` and `MULTIMODAL_ARCHITECTURES` in `seventy/config.py`, all 7 documented API routes exist in `seventy/api/server.py`, and all 3 documented Quickstart CLI subcommands (`info`, `check-model`, `panel`) exist in `seventy/__main__.py`. | Any documented architecture name string (`Qwen3_5ForConditionalGeneration`, `Qwen3_5MoeForConditionalGeneration`, `Qwen4ExpForConditionalGeneration`, `Qwen4MoeForConditionalGeneration`), FastAPI route (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, `/metrics`), or CLI subparser (`info`, `check-model`, `panel`) is missing from those files. | `not yet falsified` |
| F4 | Every decode and prefill table cell in the README `## Speed` section equals the rounded arithmetic mean (`context / mean(tokens_per_s)` for TTFT) of the corresponding `bench/results/1.9.4-{qwen4-35b-a3b,flash-next,flash-next-offload,27b}.json` array, and all 26 referenced `docs/images/*` assets exist in the repository. | Recomputing rounded means from `bench/results/1.9.4-*.json` diverges from any README table cell, or any `docs/images/*` path referenced in `README.md` is absent from the tree. | `not yet falsified` |
| F5 | The `tests/` suite passes on Linux `x86_64` with Python 3.12, and `gpu`/`model`-marked tests pass on a CUDA 12.x NVIDIA V100 (`sm_70`) host. | Running `pytest` in a clean environment matching `pyproject.toml` (plus V100 hardware for `@pytest.mark.gpu`/`model`) exits non-zero. | `untested` |
| F6 | Upstream v1.9.4 speed numbers reproduce within run-to-run ranges on a 4x Tesla V100-SXM2-32GB NVLink 250 W machine running `bench/sweep.py` with the documented models and INT8 KV cache. | Running `bench/sweep.py` on matching 4x V100-SXM2-32GB NVLink 250 W hardware with the specified checkpoints fails to complete or falls outside replicated ranges. | `untested` |

## What We Cannot Falsify

The items below are chosen normative, scope, maintenance, and licensing commitments; they carry zero weight inside formal or empirical verdicts.

- **Chosen architecture & hardware target:** Upstream's decision to specialize `seventy` for Qwen3.5/3.6/3.8/4 models on NVIDIA V100 (`sm_70`) GPUs rather than general multi-architecture or newer-GPU serving.
- **Fork maintenance policy:** Atlas3DSS's choice to keep `Atlas3DSS/seventy:main` pinned at upstream v1.9.4 with a README-only epistemic header while contributing code fixes (`fix/cgroup-memory-ipc-cleanup`) upstream rather than publishing separate fork wheels.
- **Licensing & attribution commitments:** Apache License 2.0 terms in [`LICENSE`](LICENSE), bundled third-party notices (`csrc/ggml/LICENSE`, `seventy/data/LICENSE.strata`), and verbatim preservation of upstream documentation and credits below.
- **Benchmark display suite:** Upstream's selection of four prompt types (explanation, design prose, code function, step-by-step calculation), 1,024 output tokens, thinking enabled, and sampling settings (`temperature 1.0`, `top_p 0.95`, `top_k 20`) as the published benchmark mix.

---

> *Upstream [`Ruleryak/seventy`](https://github.com/Ruleryak/seventy) documentation (commit `8bd113de4f86fe47de17622863c5e8ce8c84b674`, v1.9.4) is preserved verbatim below.*

seventy is an inference engine for Qwen models on NVIDIA V100 (sm_70) GPUs: the dense Qwen3.8-27B, the
Qwen4-35B-A3B mixture of experts, and Qwen3.8 Flash-Next. It serves an OpenAI-compatible API and has a control panel in
the browser.

**Status:** version 1.9.4, tested on 4 Tesla V100-SXM2-32GB GPUs with NVLink. The release notes list the other
tested systems.

- The design is in [docs/DESIGN.md](docs/DESIGN.md).
- To build and test the code, see [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Models

seventy serves four Qwen architectures:

- `Qwen3_5ForConditionalGeneration`: Qwen3.8-27B and smaller dense models such as Qwen3.5-2B to 9B (text, images and
  videos).
- `Qwen3_5MoeForConditionalGeneration`: Qwen3.6-35B-A3B, a mixture of experts with 3B active parameters.
- `Qwen4ExpForConditionalGeneration`: Qwen3.8 Flash-Next, a mixture of experts with 512 experts per layer (text,
  images and videos).
- `Qwen4MoeForConditionalGeneration`: Qwen4-35B-A3B, the same architecture as Flash-Next with 256 experts per layer
  and 3B active parameters (text, images and videos).

It reads NVFP4 weights (compressed-tensors and ModelOpt), FP8 weights (ModelOpt, and the block-scaled FP8 of
Hugging Face checkpoints, kept in FP16 on the GPUs), BF16 and FP16 weights, and llama.cpp GGUF files in 21 block
formats ([GGUF checkpoints](docs/ADVANCED.md#gguf-checkpoints)). A DFlash2 drafter or the model's MTP layer makes
decoding faster (speculative decoding). [docs/MOE.md](docs/MOE.md) covers the mixture-of-experts models and expert
offload to host memory. A loop adapter runs the middle layers of Qwen3.8-27B, Qwen3.6-35B-A3B or Qwen3.8 Flash-Next
several times for each token ([recurrent depth](docs/ADVANCED.md#recurrent-depth-loop-adapters)).

The **Models** page of the control panel has a recommended model of each kind with a one-click download, and checks
any Hugging Face repository before you download it.

<details>
<summary>Tested models</summary>

| Model | Use |
|---|---|
| `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` | dense target model (text, images, videos), 1 to 4 GPUs |
| `incoai/Qwen3.8-27B-DFlash2` | drafter for the model above |
| `sliderforthewin/Looped-Qwen3.8-27B` (v3.1) | loop adapter for Qwen3.8-27B (NVFP4, BF16 and GGUF checkpoints), 1 to 4 GPUs |
| `sliderforthewin/Looped-Qwen3.8-Flash-Next` (ckpt_final) | loop adapter for Qwen3.8 Flash-Next, 4 GPUs |
| `SV212/Qwen3.6-35B-A3B-Looped` | loop adapter (PEFT) for Qwen3.6-35B-A3B (NVFP4 and GGUF checkpoints), 1 to 4 GPUs |
| `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_M) | GGUF files of the 27B model, with their MTP layer as the drafter |
| `empero-ai/Qwen3.8-4B-Distill`, `empero-ai/Qwen3.8-9B-Distill`, `empero-ai/Qwen3.8-2B-Distill` | Qwen3.5-4B, 9B and 2B distilled from Qwen3.8: smaller dense models (BF16), tested on 16 GB GPUs (the 9B also with its MTP layer as the drafter) |
| `empero-ai/Qwen3.8-2B-Distill-GGUF` (Q8_0) | GGUF files of the 2B model above, with their MTP layer as the drafter |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | mixture of experts (text, images, videos), 1 to 4 GPUs, with its MTP layer as the drafter |
| `incoai/Qwen3.6-35B-A3B-DFlash2` | drafter for the model above |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (UD-Q4_K_M, UD-Q4_K_XL, MXFP4_MOE) | GGUF files of Qwen3.6-35B-A3B with their MTP layer as the drafter, and its vision projector |
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | Qwen3.6-35B-A3B distilled from Qwen3.8: mixture of experts, 1 to 4 GPUs, with its MTP layer as the drafter |
| `Qwen/Qwen4-35B-A3B` | mixture of experts (text, images, videos), BF16, 3 or 4 GPUs, with its MTP layer as the drafter |
| `Qwen/Qwen4-35B-A3B-FP8` | the same model with block-scaled FP8 experts, 3 or 4 GPUs (the GPUs keep the experts in FP16), with its MTP layer as the drafter |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | the same model with NVFP4 experts (ModelOpt), 1 to 4 GPUs (on 1 GPU, `--dense-q8` gives more KV cache) |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | DFlash2 drafter for the Qwen4-35B-A3B checkpoints: faster than the MTP layer for code and math, slower for chat, tool calls and other languages |
| `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) | GGUF files of Qwen4-35B-A3B, 1 to 4 GPUs, with the MTP file of the repository as the drafter, and its vision projector |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | mixture of experts (text, images, videos), 4 GPUs, or 3 GPUs with `--expert-offload 0.25`, with its MTP layer as the drafter |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF files of Flash-Next, 3 or 4 GPUs, with the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` as the drafter |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF files of Flash-Next with 256 of the 512 experts of each layer, 1 to 4 GPUs (1 GPU: 1 or 2 streams, `--prefill-budget 2048`, `--expert-offload 0.1` and `--max-image-pixels 4194304`, or `--no-vision` and `--expert-offload 0.05`), with the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` as the drafter |

A GGUF model reads images and videos through its vision projector file (`mmproj-*.gguf`) in the model folder; the
panel downloads it with the model.

</details>

To check a checkpoint folder before you start it:

```
seventy check-model /path/to/checkpoint
```

## Speed

These charts show the speed of seventy 1.9.4 on the 4 Tesla V100-SXM2-32GB GPUs of the test machine: tensor
parallel 4, NVLink between all GPUs, 250 W per GPU (300 W is faster), INT8 KV cache. Select a model to see its charts
and tables.

- Each request makes 1,024 tokens with thinking on and the model's recommended sampling settings (temperature 1.0,
  top_p 0.95, top_k 20).
- Each cell is four runs with four tasks: an explanation, a design note in prose, a function in code, and a
  step-by-step calculation. A drafter accepts more drafts on code and math than on prose, so the mix gives a typical
  speed.
- Each run has a fixed sampling seed, so the same code gives the same numbers.

<details>
<summary><b>Qwen4-35B-A3B</b><br>Select to show the charts and tables.</summary>

Mixture of experts `RadixArk/Qwen4-35B-A3B-NVFP4`, with the DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-total-dark.svg">
  <img alt="Qwen4-35B-A3B: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-qwen4-35b-a3b-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-stream-dark.svg">
  <img alt="Qwen4-35B-A3B: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-qwen4-35b-a3b-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-prefill-dark.svg">
  <img alt="Qwen4-35B-A3B: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-qwen4-35b-a3b-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 161 | 161 |
| 2,000 | 4 | 90 | 351 |
| 2,000 | 8 | 69 | 547 |
| 32,000 | 1 | 138 | 138 |
| 32,000 | 4 | 85 | 333 |
| 32,000 | 8 | 66 | 524 |
| 100,000 | 1 | 139 | 139 |
| 100,000 | 4 | 78 | 308 |
| 100,000 | 8 | 63 | 495 |
| 256,000 | 1 | 136 | 136 |
| 256,000 | 4 | 66 | 263 |
| 256,000 | 8 | 54 | 427 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 8,644 | 0.2 s |
| 32,000 | 13,445 | 2.4 s |
| 100,000 | 12,528 | 8.0 s |
| 256,000 | 9,087 | 28.2 s |

</details>

<details>
<summary><b>Qwen3.8 Flash-Next</b><br>Select to show the charts and tables.</summary>

Mixture of experts `nvidia/Qwen3.8-Flash-Next-FP4-Local`, with its MTP layer as the drafter.

**All experts on the GPUs.** The KV cache holds 1.96M tokens. 8 streams at 256,000 tokens of context need 2.05M
tokens, so that cell is not measured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-total-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-stream-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-prefill-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-flash-next-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 119 | 119 |
| 2,000 | 4 | 70 | 277 |
| 2,000 | 8 | 54 | 429 |
| 32,000 | 1 | 114 | 114 |
| 32,000 | 4 | 68 | 270 |
| 32,000 | 8 | 53 | 428 |
| 100,000 | 1 | 118 | 118 |
| 100,000 | 4 | 68 | 270 |
| 100,000 | 8 | 51 | 405 |
| 256,000 | 1 | 105 | 105 |
| 256,000 | 4 | 61 | 240 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 4,627 | 0.4 s |
| 32,000 | 6,982 | 4.6 s |
| 100,000 | 6,670 | 15.0 s |
| 256,000 | 5,305 | 48.3 s |

</details>

<details>
<summary><b>Qwen3.8 Flash-Next, 25 % of the experts in host memory</b><br>Select to show the charts and tables.</summary>

Mixture of experts `nvidia/Qwen3.8-Flash-Next-FP4-Local`, with its MTP layer as the drafter.

**25 % of the experts in host memory** (`--expert-offload 0.25`). The KV cache holds 2.93M tokens, so 8 streams at
256,000 tokens of context fit. Each step copies the experts that it needs from host memory over PCIe, so the cost
grows with the number of streams.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-total-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-offload-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-stream-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-offload-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-prefill-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-flash-next-offload-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 102 | 102 |
| 2,000 | 4 | 52 | 204 |
| 2,000 | 8 | 35 | 280 |
| 32,000 | 1 | 99 | 99 |
| 32,000 | 4 | 54 | 211 |
| 32,000 | 8 | 37 | 297 |
| 100,000 | 1 | 103 | 103 |
| 100,000 | 4 | 53 | 212 |
| 100,000 | 8 | 37 | 296 |
| 256,000 | 1 | 94 | 94 |
| 256,000 | 4 | 48 | 188 |
| 256,000 | 8 | 34 | 268 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 2,372 | 0.8 s |
| 32,000 | 6,468 | 4.9 s |
| 100,000 | 6,131 | 16.3 s |
| 256,000 | 5,021 | 51.0 s |

</details>

<details>
<summary><b>Qwen3.8-27B</b><br>Select to show the charts and tables.</summary>

Dense model `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4`, with the DFlash2 drafter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-total-dark.svg">
  <img alt="Qwen3.8-27B: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-27b-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-stream-dark.svg">
  <img alt="Qwen3.8-27B: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-27b-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-prefill-dark.svg">
  <img alt="Qwen3.8-27B: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-27b-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 282 | 282 |
| 2,000 | 4 | 186 | 740 |
| 2,000 | 8 | 136 | 1,075 |
| 32,000 | 1 | 210 | 210 |
| 32,000 | 4 | 147 | 589 |
| 32,000 | 8 | 106 | 836 |
| 100,000 | 1 | 195 | 195 |
| 100,000 | 4 | 110 | 438 |
| 100,000 | 8 | 75 | 590 |
| 256,000 | 1 | 157 | 157 |
| 256,000 | 4 | 75 | 297 |
| 256,000 | 8 | 43 | 342 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 3,980 | 0.5 s |
| 32,000 | 4,160 | 7.7 s |
| 100,000 | 3,274 | 30.5 s |
| 256,000 | 2,222 | 115.2 s |

</details>

- A stream is one request. With 4 streams, 4 requests run at the same time.
- In the decode tests, the prompt is in the prefix cache. Thus the decode tests measure only the generation of tokens.
- In the prefill test, the prompt is not in the cache.
- Each point is the mean of the four runs of a cell. The bar shows their range.
- To measure your own GPUs, see "Speed charts" in [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Quickstart

Start with the control panel to download a model, choose your GPUs, and run the engine.

You need Linux x86_64 (glibc 2.28 or later) and NVIDIA V100 GPUs with a working driver
([Requirements](docs/ADVANCED.md#requirements)). You do not need a CUDA toolkit or a compiler. uv installs Python 3.12
if necessary.

### 1. Install uv

Skip this step if you already have a recent version of [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Install seventy

Run as your normal user:

```bash
uv venv --python 3.12 ~/seventy-env &&
uv pip install --python ~/seventy-env --torch-backend=cu129 \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v1.9.4/seventy-1.9.4-py3-none-manylinux_2_28_x86_64.whl" &&
~/seventy-env/bin/seventy info
```

Check the reported GPUs, driver, and kernel library before continuing.

### 3. Start the control panel

If your browser is on the GPU machine:

```bash
~/seventy-env/bin/seventy panel
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/).

If your browser is on another computer, use this command instead:

```bash
~/seventy-env/bin/seventy panel --host 0.0.0.0
```

Open the URL printed in the terminal, with the address of the computer that runs seventy.

In the panel:

1. Open **Models**. Under **Recommended models**, select **Download** next to a model. What each model needs:
   - Qwen3.8-27B: one 32 GB GPU, or two 16 GB GPUs.
   - Qwen3.6-35B-A3B: one 32 GB GPU, or two 16 GB GPUs without the vision tower or with 2 streams.
   - Qwen4-35B-A3B: one 32 GB GPU and 12 GB of free host memory.
   - Qwen3.8 Flash-Next: four 32 GB GPUs (its Coder release: one).

   When the download is done, the list shows **installed, ready to use**. To use a DFlash2 drafter, also select
   **Download** next to it.
2. Open **Start**, select the model and the GPUs, review the memory plan, and select **Start engine**.

The Start page selects a downloaded DFlash2 drafter that fits the model, else the MTP layer of the model (no
download). You can change it or select **None**. See
[Draft with the MTP layer of the model](docs/ADVANCED.md#draft-with-the-mtp-layer-of-the-model).

To download another model, enter its Hugging Face repository under **Download from Hugging Face** and select
**Check**. The panel tells you if seventy can serve the model and on how many of your GPUs it fits. For a GGUF
repository, it lists the variants.

**Options** on the Start page has every engine option. The **?** next to each one tells what it changes.

The **Start** page shows the GPUs and their NVLink links, the model, the drafter and the memory plan:

![The Start page of the control panel: the GPUs and their NVLink links, the model and the drafter, and the memory plan of one GPU](docs/images/panel-start-dark.png)

The **Dashboard** shows the speed, the requests, the KV cache and the GPUs (here 6 streams at 32K tokens of
context):

![The Dashboard of the control panel: tokens per second, requests, time to first token, KV cache in use, tokens per verify step, GPU utilization and GPU power](docs/images/panel-dashboard-dark.png)

Keep the panel running. To run it in the background and at boot, see
[Run the panel as a service](docs/ADVANCED.md#run-the-panel-as-a-service).

### 4. Send a request

When the engine is ready, run this in another terminal on the GPU machine:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-QUASAR-NVFP4",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Advanced installation, startup and tuning

[docs/ADVANCED.md](docs/ADVANCED.md): requirements, installation with pip, the engine without the panel, 16 GB GPUs,
three GPUs, engine options, model downloads, network access, and the panel as a service.

## Use the API

The API base URL on the GPU machine is `http://127.0.0.1:8000/v1`. For a client on another computer, see
[Allow API access from another computer](docs/ADVANCED.md#allow-api-access-from-another-computer).
`/v1/models` gives the model name of the running engine.

- To turn thinking off for one request, add `"chat_template_kwargs": {"enable_thinking": false}` to the JSON body
  (as in the quickstart).
- For streaming, add `"stream": true` and use curl's `--no-buffer` option.

| Endpoint | Purpose |
| --- | --- |
| `/v1/chat/completions` | OpenAI-compatible chat, including streaming, tools, images, and videos |
| `/v1/completions` | OpenAI-compatible text completions |
| `/v1/models` | Available model information |
| `/tokenize` | Tokenization |
| `/detokenize` | Detokenization |
| `/health` | Engine health |
| `/metrics` | Prometheus metrics |

## Credits

seventy uses methods from these projects. Each source file that holds such a method names the project at the code
that uses it.

| Project | What seventy uses | License |
|---|---|---|
| [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), a fork of [vLLM](https://github.com/vllm-project/vllm) | The push protocol of its tensor-parallel all-reduce for sm_70: the data in a slot is also its ready flag (`csrc/allreduce.cu`); the split-D structure of its sm_70 D256 prefill attention (`flash_attention_splitd` in `csrc/flash_attention.cu`) | Apache-2.0 |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | The split of the chunked gated delta rule into a sequential state recurrence and parallel chunk outputs (`csrc/gdn_chunk.cu`) | MIT |
| [ggml](https://github.com/ggml-org/llama.cpp) (llama.cpp) | The GGUF file format, its block formats, their dequantization and the i-quant lookup tables (`seventy/gguf.py`, `seventy/gguf_tables.py`, `csrc/gguf.cu`, `csrc/gguf_tables.cuh`); the block definitions and the int8 dot products of its CUDA backend, copied with their license (`csrc/ggml/`), and the method of its `mul_mat_vec_q` kernel and its Q8_1 activations (`csrc/gguf_mmvq.cu`); the 16-entry table lookup of its `get_int_from_table_16` for 4-bit values (`csrc/gguf_gemv.cu`) | MIT |
| [Looped-Qwen3.8](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) ([loopedqwen](https://github.com/jasontitus/loopedqwen), [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)) | The format of its loop adapters and the forward pass of their passes: the entry, the mixers, the low-rank terms of each pass and LoopCD-Hidden; for Qwen4-Exp models the norms of each hyper-connection stream and the router's low-rank term (`seventy/model/loop.py`) | MIT |
| [LoopUS](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) ([looped-Qwen3.8-Qwen4](https://github.com/yhfgyyf/looped-Qwen3.8-Qwen4)) | The format of its loop adapter for Qwen4 and the forward pass of its passes: the selective gates of the entry and the exit, the step embeddings and the low-rank terms in every pass (`seventy/model/loop.py`) | Apache-2.0 |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | The chat encoding of Qwen4 models, ported from `encoding_qwen4.py` of the model repository: messages, tools and reasoning as protocol and data segments (`seventy/api/qwen4_chat.py`) | Apache-2.0 |
| [Strata](https://github.com/Niko1221/Strata) | The Q2_0 quantization of the MTP layer's experts (`seventy/model/moe.py`); the warp sum of 8 values and the staged first product of hyper-connections (`csrc/hyper.cu`); the fused gate, up and SwiGLU of the int8 expert kernel (`csrc/gguf_mmvq.cu`); Strata's license is in `seventy/data/LICENSE.strata` | MIT |

## License

seventy is licensed under the Apache License 2.0. See [LICENSE](LICENSE). The libraries that seventy installs
(PyTorch, FastAPI and others) have their own licenses. Model weights are not part of seventy.
