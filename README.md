# seventy

seventy is an inference engine for Qwen3.8 models on NVIDIA V100 (sm_70) GPUs: the dense Qwen3.8-27B, the
Qwen3.8-35B-A3B mixture of experts and Qwen3.8 Flash-Next. It serves an OpenAI-compatible API and has a control panel
in the browser.

**Status:** version 1.4.0. The tests ran on 4 Tesla V100-SXM2-32GB GPUs with NVLink. The release notes give the other
systems that the release was tested on.

- The design is in [docs/DESIGN.md](docs/DESIGN.md).
- To build and test the code, see [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Models

seventy serves the three architectures of the Qwen3.8 models:

- `Qwen3_5ForConditionalGeneration`: Qwen3.8-27B and the smaller dense distills (text, images and videos).
- `Qwen3_5MoeForConditionalGeneration`: Qwen3.8-35B-A3B, a mixture of experts with 3B active parameters.
- `Qwen4ExpForConditionalGeneration`: Qwen3.8 Flash-Next, a mixture of experts of 125B parameters (text and images).

It reads NVFP4 weights (compressed-tensors and ModelOpt), FP8 weights (ModelOpt), BF16 and FP16 weights, and the GGUF
files of llama.cpp in 20 block formats ([GGUF checkpoints](docs/ADVANCED.md#gguf-checkpoints)). A DFlash2 drafter, or
the MTP layer of the model, makes decoding faster (speculative decoding). [docs/MOE.md](docs/MOE.md) describes the
mixture-of-experts models, with expert offload to host memory.

The **Models** page of the control panel has a recommended model of each kind with a one-click download, and checks
any Hugging Face repository before you download it.

<details>
<summary>Tested models</summary>

| Model | Use |
|---|---|
| `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` | dense target model (text, images, videos), 1 to 4 GPUs |
| `incoai/Qwen3.8-27B-DFlash2` | drafter for the model above |
| `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_M) | GGUF files of the 27B model, with their MTP layer as the drafter |
| `empero-ai/Qwen3.8-4B-Distill`, `empero-ai/Qwen3.8-9B-Distill`, `empero-ai/Qwen3.8-2B-Distill` | smaller dense models (BF16), tested on 16 GB GPUs (the 9B also with its MTP layer as the drafter) |
| `empero-ai/Qwen3.8-2B-Distill-GGUF` (Q8_0) | GGUF files of a dense model, with their MTP layer as the drafter |
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | mixture of experts, 1 to 4 GPUs, with its MTP layer as the drafter |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | mixture of experts (text, images), 4 GPUs, or 3 GPUs with `--expert-offload 0.25`, with its MTP layer as the drafter |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF files of Flash-Next (text), 3 or 4 GPUs, with the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` as the drafter |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF files of Flash-Next with 256 of the 512 experts of each layer (text), 1 to 4 GPUs (1 GPU: 1 or 2 streams, `--prefill-budget 2048`, `--expert-offload 0.05`), with the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` as the drafter |

</details>

To check a checkpoint folder before you start it:

```
seventy check-model /path/to/checkpoint
```

## Speed

These charts show the speed of seventy 1.4.0 on the 4 Tesla V100-SXM2-32GB GPUs (tensor parallel 4) of the test machine, with NVLink between every pair of GPUs, at a power limit of 250 W per GPU, with the INT8 KV cache. At 300 W, the speed is higher. Thinking is on, and each request makes 512 tokens. Select a model to see its charts and tables.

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
| 2,000 | 1 | 246 | 247 |
| 2,000 | 4 | 179 | 731 |
| 2,000 | 8 | 139 | 1,099 |
| 32,000 | 1 | 217 | 217 |
| 32,000 | 4 | 139 | 554 |
| 32,000 | 8 | 101 | 780 |
| 100,000 | 1 | 202 | 202 |
| 100,000 | 4 | 110 | 446 |
| 100,000 | 8 | 69 | 556 |
| 128,000 | 1 | 194 | 194 |
| 128,000 | 4 | 99 | 402 |
| 128,000 | 8 | 59 | 478 |
| 192,000 | 1 | 162 | 162 |
| 192,000 | 4 | 83 | 330 |
| 192,000 | 8 | 48 | 384 |
| 256,000 | 1 | 149 | 149 |
| 256,000 | 4 | 68 | 274 |
| 256,000 | 8 | 41 | 319 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 3,904 | 0.5 s |
| 32,000 | 4,213 | 7.6 s |
| 100,000 | 3,210 | 31.2 s |
| 128,000 | 2,940 | 43.5 s |
| 192,000 | 2,462 | 78.0 s |
| 256,000 | 2,121 | 120.7 s |

</details>

<details>
<summary><b>Qwen3.8-35B-A3B</b><br>Select to show the charts and tables.</summary>

Mixture of experts `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M), with its MTP layer as the drafter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-35b-a3b-total-dark.svg">
  <img alt="Qwen3.8-35B-A3B: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-35b-a3b-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-35b-a3b-stream-dark.svg">
  <img alt="Qwen3.8-35B-A3B: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-35b-a3b-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-35b-a3b-prefill-dark.svg">
  <img alt="Qwen3.8-35B-A3B: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-35b-a3b-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 238 | 238 |
| 2,000 | 4 | 137 | 543 |
| 2,000 | 8 | 111 | 884 |
| 32,000 | 1 | 275 | 276 |
| 32,000 | 4 | 122 | 485 |
| 32,000 | 8 | 99 | 791 |
| 100,000 | 1 | 230 | 231 |
| 100,000 | 4 | 112 | 450 |
| 100,000 | 8 | 76 | 614 |
| 128,000 | 1 | 209 | 209 |
| 128,000 | 4 | 102 | 414 |
| 128,000 | 8 | 71 | 566 |
| 192,000 | 1 | 212 | 212 |
| 192,000 | 4 | 95 | 378 |
| 192,000 | 8 | 61 | 488 |
| 256,000 | 1 | 164 | 164 |
| 256,000 | 4 | 80 | 323 |
| 256,000 | 8 | 54 | 420 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 1,190 | 1.7 s |
| 32,000 | 4,068 | 7.9 s |
| 100,000 | 3,201 | 31.2 s |
| 128,000 | 3,014 | 42.5 s |
| 192,000 | 2,411 | 79.6 s |
| 256,000 | 2,222 | 115.2 s |

</details>

<details>
<summary><b>Qwen3.8 Flash-Next</b><br>Select to show the charts and tables.</summary>

Mixture of experts `nvidia/Qwen3.8-Flash-Next-FP4-Local`, with its MTP layer as the drafter.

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
| 2,000 | 1 | 114 | 114 |
| 2,000 | 4 | 84 | 331 |
| 2,000 | 8 | 62 | 492 |
| 32,000 | 1 | 133 | 133 |
| 32,000 | 4 | 82 | 327 |
| 32,000 | 8 | 62 | 490 |
| 100,000 | 1 | 135 | 135 |
| 100,000 | 4 | 84 | 336 |
| 100,000 | 8 | 54 | 429 |
| 128,000 | 1 | 117 | 117 |
| 128,000 | 4 | 73 | 290 |
| 128,000 | 8 | 52 | 418 |
| 192,000 | 1 | 116 | 116 |
| 192,000 | 4 | 70 | 281 |
| 192,000 | 8 | 47 | 381 |
| 256,000 | 1 | 132 | 132 |
| 256,000 | 4 | 51 | 292 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 3,944 | 0.5 s |
| 32,000 | 6,762 | 4.7 s |
| 100,000 | 6,470 | 15.5 s |
| 128,000 | 6,223 | 20.6 s |
| 192,000 | 5,629 | 34.1 s |
| 256,000 | 5,155 | 49.7 s |

8 streams at 256,000 tokens of context need more KV cache than Flash-Next with MTP has on 4 GPUs (2.05M against 1.79M tokens), so that cell is not measured.

</details>

- A stream is one request. With 4 streams, 4 requests run at the same time.
- In the decode tests, the prompt is in the prefix cache. Thus the decode tests measure only the generation of tokens.
- In the prefill test, the prompt is not in the cache.
- Each test runs two times. The bar at a point shows the range of the runs. The speed of one stream changes most
  from run to run, because the number of draft tokens that the model accepts changes with the text.
- To measure your own GPUs, see "Speed charts" in [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Quickstart

Start with the control panel to download a model, choose your GPUs, and run the engine.

You need Linux x86_64 (glibc 2.28 or later) and NVIDIA V100 GPUs with a working NVIDIA driver; see [Requirements](docs/ADVANCED.md#requirements). The wheel includes the compiled kernels; no CUDA toolkit or compiler is required. Python 3.12 is installed automatically by uv if needed.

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
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v1.4.0/seventy-1.4.0-py3-none-manylinux_2_28_x86_64.whl" &&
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

Open the URL printed in the terminal, including its access token.

In the panel:

1. Open **Models**. Under **Recommended models**, select **Download** next to a model. The list gives what each one
   needs: Qwen3.8-27B and Qwen3.8-35B-A3B run on one 32 GB GPU (or two 16 GB GPUs), Qwen3.8 Flash-Next on four 32 GB
   GPUs. The download gets every file that the model needs, and the list shows **installed, ready to use** when it is
   done. To use the DFlash2 drafter with the 27B model, also select **Download** next to it.
2. Open **Start**, select the model and the GPUs, review the memory plan, and select **Start engine**.

The drafter is optional. With the 27B model, the Start page selects the DFlash2 drafter when it is on the machine.
Or select **MTP layer of the model** as the drafter: it uses the MTP layer of the model, so you do not download a
drafter. With many short requests at the same time, MTP is faster than DFlash2. For agent work, DFlash2 is faster.
Refer to [Draft with the MTP layer of the model](docs/ADVANCED.md#draft-with-the-mtp-layer-of-the-model). The
mixture-of-experts models start with their MTP layer as the drafter.

To download another model, enter its Hugging Face repository under **Download from Hugging Face** and select
**Check**. Before a download, the panel reads the configuration and the file list of the repository. It tells you if
seventy can serve the model and on how many of your GPUs its weights fit; for a GGUF repository, it lists the
variants.

**Options** on the Start page has every option of the engine, with a **?** next to each one that tells what it
changes.

The **Start** page shows the GPUs and their NVLink links, the model and the drafter, and the memory plan of one GPU before the engine starts:

![The Start page of the control panel: the GPUs and their NVLink links, the model and the drafter, and the memory plan of one GPU](docs/images/panel-start-dark.png)

The **Dashboard** shows the speed, the requests, the KV cache and the GPUs while the engine runs (here with 6 streams at 32K tokens of context):

![The Dashboard of the control panel: tokens per second, requests, time to first token, KV cache in use, tokens per verify step, GPU utilization and GPU power](docs/images/panel-dashboard-dark.png)

Keep the panel running. To run it in the background and start it at boot, see [Run the panel as a service](docs/ADVANCED.md#run-the-panel-as-a-service).

### 4. Send a request

Once the engine is ready, open another terminal on the GPU machine:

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

[docs/ADVANCED.md](docs/ADVANCED.md) gives the requirements, installation with pip, startup without the panel,
16 GB GPUs, three GPUs, the engine options, model downloads, network access, and the panel as a service.

## Use the API

For a client on the GPU machine, the API base URL is `http://127.0.0.1:8000/v1`. For a remote client, use the GPU machine's address after you [allow API access from another computer](docs/ADVANCED.md#allow-api-access-from-another-computer).

The example model name is `Qwen3.8-27B-QUASAR-NVFP4`. Query `/v1/models` to see the model name advertised by your running engine.

Send a chat request to the local engine started by the quickstart:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-QUASAR-NVFP4",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

To disable thinking for one request, include `"chat_template_kwargs": {"enable_thinking": false}` in the JSON body, as shown in the quickstart. For streaming, include `"stream": true` and use curl's `--no-buffer` option.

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
| [Strata](https://github.com/Niko1221/Strata) | The draft vocabulary of MTP drafting (`seventy/data/draft_vocab_qwen3.bin`, with Strata's license in `seventy/data/LICENSE.strata`); the confidence stop of MTP drafts (`seventy/engine/spec_graphs.py`); the Q2_0 quantization of the MTP layer's experts (`seventy/model/moe.py`); the warp sum of 8 values and the staged first product of hyper-connections (`csrc/hyper.cu`); the fused gate, up and SwiGLU of the int8 expert kernel (`csrc/gguf_mmvq.cu`) | MIT |

## License

seventy is licensed under the Apache License 2.0. See [LICENSE](LICENSE). The libraries that seventy installs
(PyTorch, FastAPI and others) have their own licenses. Model weights are not part of seventy.
