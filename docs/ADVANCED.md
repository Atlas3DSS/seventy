# Advanced installation, startup and tuning

If you completed the [quickstart](../README.md#quickstart), seventy is already installed. This page gives the
requirements, other installation methods, startup without the panel, the engine options, model downloads,
network access, and the panel as a service.

## Requirements

- Linux x86_64 with glibc 2.28 or later, for example Ubuntu 20.04 or later, Debian 11 or later, or RHEL 8 or later. The release notes give the systems that each release was tested on. The tests of each release check that the kernel library needs glibc 2.28 at most.
- 1, 2, 3 or 4 NVIDIA V100 or V100S GPUs (16 GB or 32 GB). On a machine with more GPUs, choose 1, 2, 3 or 4 of them with `--gpus`. For three GPUs, see [Three GPUs](#three-gpus). With more than one GPU, NVLink between the GPUs is recommended. Without NVLink or PCIe peer-to-peer access, tensor parallel uses NCCL for every all-reduce, which is slower. `seventy info` shows the peer access that the driver reports. Some PCIe hosts report peer access but do not deliver the peer writes. The engine checks this when it starts. If the check fails, the engine prints a message and uses NCCL without peer-to-peer transfers. GPUs with different memory sizes can work together. Each GPU then gets the KV cache size of the smallest GPU. GPUs other than the V100 are not supported: the engine and the panel stop with an error.
- A working NVIDIA driver. `nvidia-smi` must be able to list the GPUs. Tested with drivers 580.178.04 (branch 580, the last branch for Volta) and 570.133.20. The CUDA 12.9 libraries need driver 525.60.13 or later; drivers before branch 570 are not tested.
- Enough GPU memory for your model and settings. The panel calculates a memory plan before startup.
- Internet access for the installation and the model downloads, and enough disk space: approximately 8 GB for the seventy environment (PyTorch and the CUDA libraries), up to 8 GB more for the download cache of uv or pip, 20 GB for the NVFP4 27B model, and 4 GB for its DFlash2 drafter.
- Bash and curl for the commands below. systemd is needed only for the service instructions.

The uv installation method obtains Python 3.12 if necessary. The pip alternative requires an existing Python 3.12 installation with `venv` support.

No local CUDA toolkit or compiler is required. The NVIDIA driver is still required.

## Install with uv

If uv is not installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create the environment and install the release:

```bash
uv venv --python 3.12 ~/seventy-env &&
uv pip install --python ~/seventy-env --torch-backend=cu129 \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v1.9.4/seventy-1.9.4-py3-none-manylinux_2_28_x86_64.whl"
```

All examples use the executables inside `~/seventy-env`, so you do not need to activate the environment or change your system Python.

## Alternative: install with pip

Use this instead of the uv installation method:

```bash
python3.12 -m venv ~/seventy-env &&
~/seventy-env/bin/python -m pip install \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v1.9.4/seventy-1.9.4-py3-none-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu129
```

## Check the installation

```bash
~/seventy-env/bin/seventy info
```

This reports the GPUs, NVIDIA driver, and kernel library. Resolve any reported compatibility or loading errors before starting the engine.

The commands above install version **1.9.4**, with the versions of PyTorch and the other libraries that were tested with it. Running the install command again does not select a newer seventy release; use the wheel URL from the release you want to install.

## Start with the control panel

For a browser on the GPU machine:

```bash
~/seventy-env/bin/seventy panel
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/).

To listen on all network interfaces for access from another computer:

```bash
~/seventy-env/bin/seventy panel --host 0.0.0.0
```

Open the printed URL. Anyone who can reach the port can use the panel. On a network that other people use, start
the panel with `--require-token`: every request then needs the token in the printed URL, so treat that URL as a
password. The panel token and the engine's API key are separate credentials.

The panel downloads models, calculates the memory plan, starts and stops the engine, and displays generation speed, cache use, and GPU activity. If the engine fails, the panel saves an error report and attempts to restart it using the last good settings.

After you have successfully run an engine through the panel, subsequent panel starts use the last good settings to start the engine again.

Settings, logs, and history are stored in `~/.local/state/seventy`. Use `--home` to choose another directory.

## Start without the panel

Use either a Hugging Face model ID or a local model directory for `--model` and `--draft-model`. Model IDs use the Hugging Face cache and download missing files on first use.

Start on one 32 GB GPU without a drafter. For a larger KV cache on one GPU, see [One GPU](#one-gpu).

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0
```

### 16 GB GPUs

The 27B model does not fit on one 16 GB GPU. Two 16 GB GPUs run it with the default options (8 streams). The
memory plan of the control panel gives the size of the KV cache for your GPUs and settings before the start:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0,1
```

With the DFlash2 drafter on two 16 GB GPUs, use 2 streams. With the default of 8 streams, the state of the streams and of their prefix-cache entries leaves no memory for the KV cache, and the engine
stops with a message that names the options to change:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1 \
  --max-num-seqs 2
```

Four 16 GB GPUs run the 27B model with DFlash2 and the default options.

One 16 GB GPU runs a smaller model, for example `empero-ai/Qwen3.8-4B-Distill` (BF16, Qwen3.5-4B distilled from
Qwen3.8). Fewer streams leave more memory for the KV cache:

```bash
~/seventy-env/bin/seventy engine \
  --model empero-ai/Qwen3.8-4B-Distill \
  --gpus 0 \
  --max-num-seqs 2
```

The MTP drafter also takes KV cache memory (its layer and its own KV cache). The GGUF files of the
mixture-of-experts model `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M, see [docs/MOE.md](MOE.md)) run on two
16 GB GPUs with their MTP layer.

### More GPUs

Start on four GPUs with a drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2,3
```

Start on three GPUs with a drafter (see [Three GPUs](#three-gpus)):

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2
```

The API listens on port **8000**. Use `--port` to change it. The engine runs in the foreground; press **Ctrl+C** to stop it.

See all engine options:

```bash
~/seventy-env/bin/seventy engine --help
```

## Tune the engine

The control panel has a control for each of these options (in **Options** on the **Start** page; the GPUs and the
drafter in their own steps), with a help text for each. For the engine command, add them to the command line. To see
all options:

```bash
~/seventy-env/bin/seventy engine --help
```

| Option | Default | Effect |
|---|---|---|
| `--max-num-seqs` | `8` | The number of requests that run at the same time (streams). Each stream keeps a state in GPU memory. With the prefix cache, the engine keeps 3 more states for each stream. Fewer streams leave more memory for the KV cache. |
| `--max-model-len` | the model's limit (262,144 tokens) | The maximum length of one request: the prompt and the output together. |
| `--yarn-factor` | off | Extends the context with YaRN by this factor over the model's trained length, for example `2`: 262,144 to 524,288 tokens. The answers at short contexts can change a little. A model whose configuration already has YaRN does not need it. |
| `--expert-offload` | `0` | Mixture-of-experts models with NVFP4 or GGUF experts: the share (0 to 0.95) of each GPU's routed experts that stays in host memory. See [docs/MOE.md](MOE.md). |
| `--expert-profile` | the model's built-in profile | With `--expert-offload`: a file of expert use counts. The most used experts stay on the GPU, and the engine adds the counts of each run to the file when it stops. |
| `--gpu-memory-utilization` | `1.0` | The part of each GPU's memory that seventy can use. When it starts, the engine measures the memory that its largest steps need (a prompt step of the whole prefill budget, the largest image, the CUDA graphs) and keeps that free. The KV cache gets the memory that remains after the weights, the stream states and that reserve. Lower it only to leave memory to other programs on the same GPUs. |
| `--activation-reserve` | measured at start | The memory, in GiB, that each GPU keeps free for activations and CUDA graphs. By default the engine measures it (the log shows `keeping ... GiB free on each GPU` and its parts). A smaller `--prefill-budget`, a smaller `--max-image-pixels` or `--no-vision` make it smaller. |
| `--kv-cache-dtype` | `int8` | With `fp16`, the KV cache is in FP16. Each token then needs two times the memory. |
| `--cache-entries` | three per stream, fewer when memory is tight | The number of earlier prompts and replies that the prefix cache keeps in GPU memory, besides the running requests. Each one keeps a state in GPU memory, like a stream. More entries help many clients that come back to their conversations. With the host memory tier (`--host-cache-gib`, on by default), the default is smaller, down to one per stream, when these states would take more than a tenth of the memory for the KV cache and the states: the other entries wait in host memory, and one that comes back costs a copy of a few milliseconds. On one GPU this gives the KV cache room for longer contexts (Qwen4-35B-A3B GGUF with the DFlash2 drafter: 365,000 KV tokens instead of 255,000). |
| `--mtp-tokens` | `4` (`3` for Qwen4 MoE models) | With `--draft-model mtp`: the tokens that the MTP layer drafts for each step. |
| `--mtp-experts` | `model` | GGUF mixture-of-experts models with `--draft-model mtp`: `q2_0` stores the routed experts of the MTP layer in 2 bits, in about a quarter of the memory of 8 bits. The output does not change; fewer drafts can be accepted. |
| `--ngram-table` | `auto` | Qwen4-Exp models (Qwen4, Flash-Next): how the GPUs reach the n-gram table, which they never hold. `preload` keeps a copy in pinned host memory (the fastest), `mapped` reads the rows that each step needs from the model file (the page cache keeps them while memory is free), `stream` reads them from the file for each step and keeps almost nothing in memory (the slowest; for machines with little memory). `auto` preloads when the table takes at most half of the free host memory, else `mapped`. See [MOE.md](MOE.md). In the panel: **N-gram table** in **Options**. |
| `--dense-q8` | off | Keeps the dense BF16 and FP16 weights (and a BF16 output head) in 8-bit blocks (Q8_0, as in GGUF Q8_0 files): half their GPU memory, which goes to the KV cache, and faster decoding of one or a few streams. The output can change a little. For example, `RadixArk/Qwen4-35B-A3B-NVFP4` on one 32 GB GPU: 327,000 KV tokens without it, 539,000 with it. |
| `--gguf-int8` | off | GGUF models: multiplies the weights with activations rounded to 8 bits, as llama.cpp does. Faster on some shapes; the output can change a little. By default the products are exact. |
| `--host-cache-gib` | a quarter of the free RAM | The host memory (GiB, for all GPUs together) for prefix-cache entries that must leave the GPUs: when the KV cache is full, or when there are more conversations than entries. They move to the RAM instead of being dropped, and so does a request that must wait for memory (preemption). When the conversation comes back, the engine copies its prompt back to the GPUs instead of reading it again. `0` turns it off. The engine locks this memory while it runs. |
| `--no-prefix-cache` | the prefix cache is on | Stops the reuse of earlier prompt text, for example a system prompt or the earlier turns of a chat. This releases the 3 extra states for each stream, but the engine must read repeated prompt text again. |
| `--prefill-budget` | `8192` | The number of prompt tokens in one engine step. A smaller value needs less activation memory, but the engine reads long prompts more slowly. |
| `--no-cuda-graphs` | CUDA graphs are on | Runs without CUDA graphs. Decoding is slower. Use it only to find a problem. |
| `--no-vision` | the vision tower is on | Does not load the vision tower: the engine reads text only and refuses requests with images or videos. The memory of the vision weights goes to the KV cache (about 0.9 GiB for the 27B model, divided over the GPUs). This helps most on one GPU. In the panel: **Vision tower** in **Options**. |
| `--default-chat-template-kwargs` | none | Chat template settings for all requests, for example `'{"enable_thinking": false}'` or `'{"preserve_thinking": true}'`. A request's own `chat_template_kwargs` replace the same keys. With `preserve_thinking`, the prompt keeps the thinking of earlier replies, so each request of an agent starts with the text of the request before it and reads it from the prefix cache (Qwen3.6 templates drop earlier thinking by default, Qwen3.8 templates keep it). The panel sends `{"preserve_thinking": true}` unless **Keep the thinking of earlier turns** is off. |
| `--max-tokens-default` | the remaining context | The maximum number of output tokens for a request that does not set `max_tokens`. |
| `--max-image-pixels` | the model's limit | The engine makes larger images smaller, to this number of pixels. |
| `--max-images-per-request` | `20` | The maximum number of images in one request. |
| `--max-videos-per-request` | `1` | The maximum number of videos in one request. |

The KV cache holds the context of all running requests together. A prompt that is larger than the KV cache gets
an error. The engine prints the size of the KV cache at startup, for example `cache 188256 KV tokens on each GPU`.
The panel shows it in its memory plan.

### Three GPUs

The 27B model has 4 KV heads, and 3 GPUs cannot hold equal parts of them. Thus each of the 3 GPUs keeps 2 KV heads:
GPU 0 keeps heads 0 and 1, GPU 1 keeps heads 1 and 2, and GPU 2 keeps heads 2 and 3. Each GPU computes the query
heads of its KV heads, but adds only its own 8 of the 24 query heads to the output. The Gated DeltaNet heads, the
MLP and the vocabulary split in the same way into parts that are almost equal.

- The KV cache of each GPU holds the same bytes per token as with 2 GPUs, but the weights take less memory, so the
  KV cache holds more tokens than on 2 GPUs.
- Decoding is faster than on 2 GPUs and slower than on 4 GPUs.
- At long context, the gain over 2 GPUs is small: each GPU reads the keys and values of 2 KV heads, as with
  2 GPUs.

### One GPU

On one GPU, the stream states use a large part of the memory. Each stream needs about 147 MiB on one GPU
(73 MiB on each of 2 GPUs, 37 MiB on each of 4 GPUs). With the prefix cache, each stream needs four times that.
On one 32 GB V100, the KV cache is small with the default 8 streams and about three times larger with one
stream. The memory plan of the control panel gives the size for your settings.

To start on one 32 GB GPU with one stream:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0 \
  --max-num-seqs 1
```

### Draft with the MTP layer of the model

The Qwen3.8 27B model has its own MTP layer (multi-token prediction). The engine can use this layer as the
drafter, in place of DFlash2. Then you do not download a drafter.

On 4 V100 GPUs with NVLink at 250 W, the two drafters gave about the same speed (two runs of each cell, 512
tokens, thinking on):

| Context (tokens) | 1 stream, DFlash2 | 1 stream, MTP | 8 streams in total, DFlash2 | 8 streams in total, MTP |
|---:|---:|---:|---:|---:|
| 2,000 | 234 to 338 | 203 to 252 | 1,076 to 1,142 | 1,078 to 1,079 |
| 32,000 | 202 to 217 | 216 to 238 | 823 to 825 | 836 to 848 |
| 100,000 | 159 to 198 | 153 to 200 | 529 to 551 | 489 to 572 |

The speed of one stream changes much from run to run, because the number of accepted drafts changes with the text.
MTP needs no separate drafter.

To start on four GPUs with the MTP drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model mtp \
  --gpus 0,1,2,3
```

To use the MTP drafter in the control panel:

1. On the **Start** page, in **2. Model**, set **Drafter** to **MTP layer of the model**.
2. Optional: change **MTP draft tokens per step** (1 to 7; the default is 4, and 3 for Qwen4 models). This is the
   same as `--mtp-tokens`.

If the model has no MTP layer, the panel disables this option.

## Recurrent depth (loop adapters)

A loop adapter runs the middle layers of the model more than once for each token. Between the passes, small trained
layers of the adapter (an entry, a mixer before each layer and low-rank terms on the projections) prepare the next
pass. Each token takes longer, and each extra pass keeps a KV cache and a state of its own.

seventy reads these adapters (seventy downloads only the adapter file and the files it needs beside it):

| Adapter | License | Model | Core layers | Passes (default) | Files |
|---|---|---|---|---|---|
| [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | MIT | Qwen3.8-27B | 24 to 39 | 1 to 4 (3) | `v3.1/ckpt_200.safetensors` and its JSON file |
| [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) | MIT | Qwen3.8 Flash-Next | 16 to 31 | 1 to 9 (2) | `ckpt_final.safetensors` and its JSON file |
| [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | MIT | Qwen4-35B-A3B | 12 to 27 | 1 to 3 (3) | `ckpt_best_alesha_v3.safetensors` and its JSON file |
| [SV212/Qwen3.6-35B-A3B-Looped](https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped) | Apache-2.0 | Qwen3.6-35B-A3B | 12 to 27 | 1 to 3 (3) | `adapter_model.safetensors`, `adapter_config.json`, `train_meta.json`, `router_weights.safetensors` |
| [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) (LoopUS) | Apache-2.0 | Qwen4-35B-A3B | 12 to 27 | 1 to 4 (3) | `loopus_adapter.pt`, `adapter_config.json` |

One pass is the model as it is. The adapters work with the NVFP4, BF16 and GGUF checkpoints of their model. A GGUF
Flash-Next with half of the experts (as the Coder files) does not fit the Flash-Next adapter, whose router terms are
for 512 experts. The 35B-A3B adapter is of another kind (a PEFT LoRA): each extra pass starts from the core layers' input mixed
with the last pass's output by a learned gate, its low-rank terms act on every layer in every pass, and its routers
replace the model's. The Qwen4 adapter (LoopUS) is a third kind: its low-rank terms act on the core layers in every
pass, the first too (so one pass is the model with its fine-tuned core, not the model as it is), each extra pass
starts from the core layers' input mixed with the last pass's output by a gate that the two inputs set, and its
output moves the last pass's output towards its own by a second such gate. On one GPU with the UD-Q4_K_XL GGUF and 3
passes, tokens come at about half the speed of the model as it is.

| Option | Default | Effect |
|---|---|---|
| `--loop-adapter` | none | The loop adapter: a `.safetensors` file (its JSON file next to it), a folder of the adapter repository, or its Hugging Face model ID (seventy then downloads only the adapter files). |
| `--loop-passes` | the adapter's default | The passes of the core layers (1: the model as it is). |

To start the 27B model on four GPUs with 3 passes:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-27B \
  --gpus 0,1,2,3
```

To start Qwen4-35B-A3B (GGUF files, see [docs/MOE.md](MOE.md)) on one GPU with the LoopUS adapter and 3 passes:

```bash
~/seventy-env/bin/seventy engine \
  --model ./qwen4-gguf/UD-Q4_K_XL \
  --loop-adapter yhfgyyf/loop-Qwen4-35B-A3B-FP8 \
  --max-num-seqs 2 \
  --no-vision \
  --gpus 0
```

To start Qwen3.6-35B-A3B on one GPU with 3 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --loop-adapter SV212/Qwen3.6-35B-A3B-Looped \
  --draft-model mtp \
  --gpus 0
```

To start Flash-Next on four GPUs with 2 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.8-Flash-Next-FP4-Local \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-Flash-Next \
  --draft-model mtp \
  --gpus 0,1,2,3
```

In the control panel, download the adapter on the **Models** page (**Loop adapter**). Then, on the **Start** page,
**Loop passes** in **Options** offers 2, 3 or 4 passes for the models that an adapter fits, and marks the adapter's
default.

Each adapter takes 0.2 to 0.35 GB of the memory of each GPU. Each extra pass keeps its own KV cache, and its own Gated
DeltaNet state for each stream and each prefix cache entry, so the KV cache holds fewer tokens. The panel's plan
shows the number before the start.

Speed on one V100 at 300 W: Qwen3.8-27B QUASAR NVFP4, a prompt of 2,000 tokens, 256 output tokens, two runs of each
cell, output tokens per second of all streams together:

| Passes | Drafter | 1 stream | 4 streams | KV cache tokens |
|---:|---|---:|---:|---:|
| 1 | MTP | 91 | 259 | 245,584 |
| 2 | MTP | 75 | 223 | 164,720 |
| 3 | MTP | 62 | 168 | 122,160 |
| 4 | MTP | 60 | 152 | 94,368 |
| 1 | DFlash2 | 97 | 226 | 149,856 |
| 3 | DFlash2 | 65 | 146 | 52,016 |

Qwen3.8 Flash-Next FP4-Local on four V100 GPUs at 250 W, MTP drafter, the same test:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 183 | 464 | 2,120,336 |
| 2 | 117 | 294 | 1,474,688 |
| 3 | 79 | 228 | 1,159,200 |

Qwen3.6-35B-A3B NVFP4 on one V100 at 300 W, MTP drafter, the same test:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 214 | 533 | 669,952 |
| 3 | 111 | 260 | 325,408 |

The speed of one stream changes with the text, because the number of accepted drafts changes. On four GPUs with the
BF16 checkpoint of the 27B, 3 passes keep 57 % of the KV cache tokens of one pass (1,175,392 of 2,055,440). Prompt
reading slows down about as much: the 27B on one GPU reads a prompt of 32,000 tokens at 1,141 tokens/s with 1 pass and
779 with 3 passes.

Checks of the outputs:

- With 3 passes, the greedy outputs with the MTP drafter, with the DFlash2 drafter and without a drafter are the same.
- The mean negative log-likelihood of the first 2,048 tokens of the WikiText-2 test text (lower is better):

  | Checkpoint | GPUs | 1 pass | 2 passes | 3 passes |
  |---|---:|---:|---:|---:|
  | Qwen3.8-27B (BF16) | 4 | 1.5859 | 1.5868 | 1.5852 |
  | QUASAR NVFP4 | 1 | 1.6311 | | 1.6221 |
  | QUASAR NVFP4 | 2 | | | 1.6219 |
  | QUASAR NVFP4 | 3 | | | 1.6218 |
  | QUASAR NVFP4 | 4 | | | 1.6220 |

The gain is in hard tasks with a reply limit. On the 30 problems of AIME 2025, with thinking on, replies of up to
16,384 tokens, one reply for each problem and the MTP drafter:

| Model | GPUs (streams) | Passes | Solved | Mean reply length (tokens) | Replies cut at the limit |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B QUASAR NVFP4 | 1 (4) | 1 | 15 | 10,781 | 15 |
| | | 3 | 26 | 7,432 | 4 |
| Qwen3.8 Flash-Next FP4-Local | 4 (8) | 1 | 19 | 10,038 | 11 |
| | | 2 | 24 | 7,825 | 6 |
| Qwen3.6-35B-A3B NVFP4 | 1 (4) | 1 | 4 | 16,210 | 26 |
| | | 3 | 13 | 10,086 | 10 |

With GGUF files the gains are of the same kind, smaller for the 27B: Qwen3.6-35B-A3B UD-Q4_K_XL solved 14 of 30 with 3
passes (1 pass: 3) with 35 % fewer tokens, and Qwen3.8-27B UD-Q4_K_M 18 of 30 (1 pass: 16) with 21 % fewer tokens.

With the 27B and Flash-Next, all 30 problems took about the same time with and without the loop: the replies are
shorter, the tokens slower. The 35B-A3B without the loop thinks longer than the limit on most problems. On easy tasks
there is no gain: on the first 60 problems of GSM8K, the 27B with 1 pass solved 59 with replies of 333 tokens on
average, and with 3 passes 58 with 315 tokens. The adapters' authors report similar gains on math and code tasks,
and an independent test ([NInfer](https://github.com/iamwavecut/ninfer-all/blob/master/docs/looped-qwen.md)) on AIME
2025 with the 27B.

## Download models in advance

You can prefetch the same models used by the panel and the command-line engine:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
```

For the optional drafter:

```bash
~/seventy-env/bin/hf download incoai/Qwen3.8-27B-DFlash2
```

These commands use the Hugging Face cache. The output of each command ends with `path:` and the downloaded directory. You can also give that directory to the engine.

To keep a model in a named directory:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --local-dir "$HOME/models/seventy/qwen-27b" &&
~/seventy-env/bin/seventy engine \
  --model "$HOME/models/seventy/qwen-27b" \
  --gpus 0
```

## GGUF checkpoints

seventy reads the GGUF files of llama.cpp for three Qwen architectures: `qwen35` (Qwen3.8-27B and dense Qwen3.5
models), `qwen35moe` (Qwen3.6-35B-A3B) and `qwen4exp` (Qwen3.8 Flash-Next, also with some of its experts pruned, for
example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, and Qwen4-35B-A3B). It reads the block formats Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL, IQ4_XS and MXFP4 (the `MXFP4_MOE` variants), and F32, F16 and BF16.

- The routed experts, the projections and the output head stay in their GGUF blocks on the GPUs, so the weights
  take about the size of the files. A block-quantized embedding table stays in page-locked host memory: a step reads
  only the rows of its tokens. The norms are in FP16. `--expert-offload` keeps a share of the routed experts in host
  memory, as for NVFP4 experts.
- Decoding multiplies the weights in their blocks with the FP16 activations on the tensor cores, with FP32 sums. The
  results are exact (the same as the product of the dequantized weights) for Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ2_S,
  IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and MXFP4. The other formats use llama.cpp's 4-way int8 dot product, as all formats do
  with `--gguf-int8`. In prompts, the experts of the exact formats use a tiled kernel of the same kind, and the
  other weights are dequantized to FP16 for cuBLAS.
- `--draft-model mtp` uses the MTP layer of the model file when it has one (for example unsloth's 27B files and
  empero-ai's 35B-A3B files), or an MTP file (`mtp-*.gguf`) in the same folder or in its `MTP` subfolder.
- The vision tower of a GGUF model is in a separate vision projector file (`mmproj-*.gguf`, llama.cpp's
  `qwen3vl_merger`). With that file in the model folder, the model reads images and videos; without it, text only.
- A GGUF folder holds the GGUF files of one variant (all of its shards), and the `config.json` and the tokenizer files
  of the Hugging Face model (for Qwen4 models, `encoding_qwen4.py` and the `tokenizer-compat` folder). The
  `quantization_config` of that `config.json` does not apply.

In the control panel, on **Models**, enter the repository, select **Check**, choose a variant and select
**Download**. The variant list gives the size of each variant on the GPUs and in host memory, and on how many of your
GPUs it fits. The panel downloads the variant, the configuration and tokenizer files of the base model, and an MTP
file when the variant has no MTP layer, and makes the model folder. **Recommended models** has GGUF models with a
one-click download.

Without the panel, for example `unsloth/Qwen3.8-27B-GGUF` (variant UD-Q4_K_M, 16.6 GB, with its MTP layer):

1. Download the GGUF file and its vision projector file into a new folder:

   ```bash
   ~/seventy-env/bin/hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf mmproj-F16.gguf \
     --local-dir "$HOME/models/seventy/qwen3.8-27b-gguf"
   ```

   Without `mmproj-F16.gguf`, the model reads text only.

2. Download the configuration, the tokenizer and the image settings of the Hugging Face model into the same folder:

   ```bash
   ~/seventy-env/bin/hf download Qwen/Qwen3.8-27B config.json generation_config.json tokenizer.json \
     tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json \
     video_preprocessor_config.json --local-dir "$HOME/models/seventy/qwen3.8-27b-gguf"
   ```

3. Start the engine on one GPU with the MTP layer as the drafter:

   ```bash
   ~/seventy-env/bin/seventy engine \
     --model "$HOME/models/seventy/qwen3.8-27b-gguf" \
     --gpus 0 \
     --draft-model mtp
   ```

You can run each download again: `hf download` skips the files that it has. For the GGUF files of Flash-Next and
Qwen4-35B-A3B, see [docs/MOE.md](MOE.md).

## Use a Hugging Face mirror

Set `HF_ENDPOINT` before starting a download, the panel, or the engine. Enter your mirror's full URL when prompted:

```bash
read -r -p 'Hugging Face mirror URL: ' HF_ENDPOINT
export HF_ENDPOINT
```

Then run the relevant command in that terminal. This setting applies to programs started from that shell. For the systemd service, configure `HF_ENDPOINT` with an `Environment=` entry in the service's `[Service]` section.

## Allow API access from another computer

Set an API key and bind the engine to all network interfaces. This example uses GPUs 2 and 3:

```bash
read -r -s -p 'API key: ' SEVENTY_API_KEY
printf '\n'
if [ -z "$SEVENTY_API_KEY" ]; then
  printf 'Error: the API key cannot be empty. Engine not started.\n' >&2
else
  export SEVENTY_API_KEY
  ~/seventy-env/bin/seventy engine \
    --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
    --draft-model incoai/Qwen3.8-27B-DFlash2 \
    --gpus 2,3 \
    --host 0.0.0.0
fi
```

Use a nonempty key. Configure your client with the GPU machine's address, port **8000**, the `/v1` base path, and the same API key. Authenticated requests use the `Authorization: Bearer` header.

Opening the panel to the network does not automatically open the engine API to the network.

## Run the panel as a service

First configure and successfully start the engine through the panel so it has settings to restore. Stop the foreground panel with **Ctrl+C** before starting the service.

Create the user service:

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/seventy.service <<'EOF'
[Unit]
Description=seventy control panel

[Service]
Type=exec
ExecStart=%h/seventy-env/bin/seventy panel
Environment=PYTHONUNBUFFERED=1
KillMode=mixed
TimeoutStopSec=90
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
```

This unit uses local browser access. For access from another computer, change its `ExecStart` line to:

```ini
ExecStart=%h/seventy-env/bin/seventy panel --host 0.0.0.0
```

Start it now and enable startup without an interactive login:

```bash
systemctl --user daemon-reload &&
systemctl --user enable --now seventy.service &&
sudo loginctl enable-linger "$USER"
```

The panel restores the last good engine settings when it starts. The panel prints its URL in the service log (with
the token, if you added `--require-token`):

```bash
journalctl --user -u seventy.service -b -n 50 --no-pager
```

Useful service commands:

| Action | Command |
| --- | --- |
| Show status | `systemctl --user status seventy.service` |
| Follow logs | `journalctl --user -u seventy.service -f` |
| Stop the panel and its engine | `systemctl --user stop seventy.service` |
| Restart the panel and its engine | `systemctl --user restart seventy.service` |
| Stop and disable automatic startup | `systemctl --user disable --now seventy.service` |

After editing the service file, apply the changes:

```bash
systemctl --user daemon-reload &&
systemctl --user restart seventy.service
```
