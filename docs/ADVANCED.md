# Advanced installation, startup and tuning

This page covers the requirements, other ways to install, the engine without the panel, the engine options, model
downloads, network access, and the panel as a service.

## Requirements

- Linux x86_64 with glibc 2.28 or later, for example Ubuntu 20.04, Debian 11 or RHEL 8, or later. The release notes
  list the systems that each release was tested on.
- 1, 2, 3 or 4 NVIDIA V100 or V100S GPUs (16 GB or 32 GB). Other GPUs are not supported.
  - On a machine with more GPUs, choose up to 4 with `--gpus`. For 3 GPUs, see [Three GPUs](#three-gpus).
  - With more than one GPU, NVLink is recommended. Without NVLink or PCIe peer-to-peer access, every all-reduce goes
    through NCCL, which is slower. `seventy info` shows the peer access that the driver reports. The engine checks
    the peer writes when it starts, and uses NCCL if they fail.
  - GPUs with different memory sizes can work together. Each GPU then gets the KV cache size of the smallest GPU.
- An NVIDIA driver that lists the GPUs in `nvidia-smi`. Tested with 580.178.04 (branch 580, the last branch for Volta)
  and 570.133.20. Drivers before branch 570 are not tested.
- Disk space: about 8 GB for the seventy environment, up to 8 GB for the download cache of uv or pip, 20 GB for the
  NVFP4 27B model, and 4 GB for its DFlash2 drafter.
- Internet access for the installation and the model downloads.
- Bash and curl. systemd only for the service.

You do not need a CUDA toolkit or a compiler. uv installs Python 3.12 if necessary. With pip, you need Python 3.12
with `venv`.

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

All examples use the executables in `~/seventy-env`. You do not need to activate the environment.

## Alternative: install with pip

Use this instead of uv:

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

This shows the GPUs, the driver and the kernel library. Fix any error that it shows before you start the engine.

The commands above install version **1.9.4** with the library versions that were tested with it. To update, run the
install command again with the wheel URL of the new release.

## Start with the control panel

For a browser on the GPU machine:

```bash
~/seventy-env/bin/seventy panel
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/).

For a browser on another computer:

```bash
~/seventy-env/bin/seventy panel --host 0.0.0.0
```

Open the printed URL. Anyone who can reach the port can use the panel. On a shared network, add `--require-token`:
each request then needs the token in the printed URL, so keep that URL secret. The panel token and the engine's API
key are separate.

The panel downloads models, makes the memory plan, starts and stops the engine, and shows speed, cache use and GPU
activity. If the engine fails, the panel saves an error report and restarts the engine with the last good settings.
After the engine has run once from the panel, the panel starts it with the last good settings each time it starts.

Settings, logs and history are in `~/.local/state/seventy`. Use `--home` to choose another folder.

## Start without the panel

`--model` and `--draft-model` take a Hugging Face model ID or a local model folder. With a model ID, the engine
downloads missing files into the Hugging Face cache.

One 32 GB GPU, no drafter (for a larger KV cache, see [One GPU](#one-gpu)):

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0
```

Four GPUs with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2,3
```

Three GPUs with the DFlash2 drafter (see [Three GPUs](#three-gpus)):

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2
```

The API listens on port **8000** (`--port` changes it). The engine runs in the foreground; press **Ctrl+C** to stop
it. All options:

```bash
~/seventy-env/bin/seventy engine --help
```

### 16 GB GPUs

The 27B model does not fit on one 16 GB GPU. Two 16 GB GPUs run it with the default options:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0,1
```

With the DFlash2 drafter on two 16 GB GPUs, use 2 streams. With 8 streams there is no memory left for the KV cache,
and the engine stops with a message that names the options to change:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1 \
  --max-num-seqs 2
```

Four 16 GB GPUs run the 27B model with DFlash2 and the default options.

One 16 GB GPU runs a smaller model, for example `empero-ai/Qwen3.8-4B-Distill` (BF16). Fewer streams give a larger
KV cache:

```bash
~/seventy-env/bin/seventy engine \
  --model empero-ai/Qwen3.8-4B-Distill \
  --gpus 0 \
  --max-num-seqs 2
```

The GGUF files of `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M, see [docs/MOE.md](MOE.md)) run on two 16 GB GPUs
with their MTP layer as the drafter.

### Three GPUs

The 27B model has 4 KV heads, so on 3 GPUs each GPU keeps 2 of them. The results:

- The KV cache holds more tokens than on 2 GPUs.
- Decoding is faster than on 2 GPUs and slower than on 4 GPUs.
- At long context, the gain over 2 GPUs is small.

### One GPU

On one GPU, the stream states take a large part of the memory: about 147 MiB for each stream of the 27B model, four
times that with the prefix cache. One stream gives about three times the KV cache of the default 8 streams. The memory
plan of the panel gives the size for your settings.

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0 \
  --max-num-seqs 1
```

## Tune the engine

The **Options** of the panel's **Start** page have a control and a help text for each of these options. For the
engine command, add them to the command line.

| Option | Default | Effect |
|---|---|---|
| `--max-num-seqs` | `8` | The requests that run at the same time (streams). Each stream keeps a state in GPU memory, and the prefix cache keeps 3 more for each stream. Fewer streams give a larger KV cache. |
| `--max-model-len` | the model's limit (262,144 tokens) | The maximum length of one request, prompt and output together. |
| `--yarn-factor` | off | Extends the context with YaRN by this factor, for example `2`: 262,144 to 524,288 tokens. Answers at short contexts can change a little. Not needed if the model's configuration already has YaRN. |
| `--expert-offload` | `0` | Mixture-of-experts models with NVFP4 or GGUF experts: the share (0 to 0.95) of each GPU's routed experts that stays in host memory. See [docs/MOE.md](MOE.md). |
| `--expert-profile` | the model's built-in profile | With `--expert-offload`: a file of expert use counts. The most used experts stay on the GPU. The engine adds the counts of each run to the file when it stops. |
| `--gpu-memory-utilization` | `1.0` | The share of each GPU's memory that seventy uses. Lower it only to leave memory for other programs. |
| `--activation-reserve` | measured at start | GPU memory (GiB) kept free for activations and CUDA graphs. The log shows the measured value (`keeping ... GiB free on each GPU`). A smaller `--prefill-budget` or `--max-image-pixels`, or `--no-vision`, makes it smaller. |
| `--kv-cache-dtype` | `int8` | `fp16` keeps the KV cache in FP16, at twice the memory per token. |
| `--cache-entries` | 3 per stream, fewer when memory is tight | Earlier conversations that the prefix cache keeps on the GPUs, besides the running requests. Each keeps a state, as a stream does. With the host tier (`--host-cache-gib`, on by default), the default goes down to 1 per stream when the states would take more than a tenth of the memory for the KV cache and the states. The other entries wait in host memory. On one GPU this gives longer contexts (Qwen4-35B-A3B GGUF with DFlash2: 365,000 KV tokens instead of 255,000). |
| `--mtp-tokens` | `4` (`3` for Qwen4 MoE models) | With `--draft-model mtp`: the tokens that the MTP layer drafts for each step. |
| `--mtp-experts` | `model` | GGUF mixture-of-experts models with `--draft-model mtp`: `q2_0` keeps the routed experts of the MTP layer in 2 bits, in about a quarter of the memory. The output does not change; fewer drafts can be accepted. |
| `--ngram-table` | `auto` | Qwen4-Exp models (Qwen4, Flash-Next): how the GPUs read the n-gram table. `preload` keeps a copy in pinned host memory (fastest). `mapped` reads the rows from the model file through the page cache. `stream` reads them from the file for each step and keeps almost nothing in memory (slowest; for machines with little RAM). `auto` preloads when the table takes at most half of the free host memory, else `mapped`. See [MOE.md](MOE.md). |
| `--dense-q8` | off | Keeps the dense BF16 and FP16 weights (and a BF16 output head) in 8-bit blocks (Q8_0). This halves their GPU memory, which goes to the KV cache, and decodes one or a few streams faster. The output can change a little. Example: `RadixArk/Qwen4-35B-A3B-NVFP4` on one 32 GB GPU has 327,000 KV tokens without it and 539,000 with it. |
| `--gguf-int8` | off | GGUF models: multiplies the weights with activations rounded to 8 bits, as llama.cpp does. Faster on some shapes; the output can change a little. |
| `--host-cache-gib` | a quarter of the free RAM | Host memory (GiB, all GPUs together) for prefix-cache entries that leave the GPUs and for requests that wait for memory. A conversation that comes back is copied back to the GPUs instead of read again. `0` turns it off. The engine locks this memory while it runs. |
| `--no-prefix-cache` | the prefix cache is on | Stops the reuse of earlier prompt text (a system prompt, earlier turns of a chat). This frees the 3 extra states for each stream, but repeated prompt text is read again. |
| `--prefill-budget` | `8192` | The prompt tokens in one engine step. A smaller value needs less activation memory and reads long prompts more slowly. |
| `--no-cuda-graphs` | CUDA graphs are on | Runs without CUDA graphs. Decoding is slower. Use it only to find a problem. |
| `--no-vision` | the vision tower is on | Does not load the vision tower. The engine reads text only and refuses images and videos. The vision weights' memory goes to the KV cache (about 0.9 GiB for the 27B model, divided over the GPUs). |
| `--default-chat-template-kwargs` | none | Chat template settings for all requests, for example `'{"enable_thinking": false}'` or `'{"preserve_thinking": true}'`. A request's own `chat_template_kwargs` replace the same keys. `preserve_thinking` keeps the thinking of earlier replies in the prompt, so each agent request reads the earlier text from the prefix cache. The panel sends `{"preserve_thinking": true}` unless **Keep the thinking of earlier turns** is off. |
| `--max-tokens-default` | the remaining context | The maximum output tokens for a request that does not set `max_tokens`. |
| `--max-image-pixels` | the model's limit | Larger images are made smaller, to this number of pixels. |
| `--max-images-per-request` | `20` | The maximum images in one request. |
| `--max-videos-per-request` | `1` | The maximum videos in one request. |

The KV cache holds the context of all running requests together. A prompt larger than the KV cache gets an error.
The engine prints the size at startup, for example `cache 188256 KV tokens on each GPU`, and the panel shows it in
its memory plan.

### Draft with the MTP layer of the model

The engine can use the model's own MTP layer as the drafter instead of a DFlash2 drafter. You then do not download a
drafter. With the 27B model on 4 GPUs, the two drafters give about the same speed.

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model mtp \
  --gpus 0,1,2,3
```

In the panel: on the **Start** page, in **2. Model**, set **Drafter** to **MTP layer of the model**. **MTP draft
tokens per step** is the same as `--mtp-tokens`. If the model has no MTP layer, this choice is off.

## Recurrent depth (loop adapters)

A loop adapter runs the middle (core) layers of the model more than once for each token, with small trained layers
between the passes. Tokens are slower, and each extra pass keeps its own KV cache and state, so the KV cache holds
fewer tokens. One pass is the model as it is (except LoopUS, which also changes the first pass).

seventy downloads only the adapter files:

| Adapter | License | Model | Core layers | Passes (default) | Files |
|---|---|---|---|---|---|
| [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | MIT | Qwen3.8-27B | 24 to 39 | 1 to 4 (3) | `v3.1/ckpt_200.safetensors` and its JSON file |
| [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) | MIT | Qwen3.8 Flash-Next | 16 to 31 | 1 to 9 (2) | `ckpt_final.safetensors` and its JSON file |
| [SV212/Qwen3.6-35B-A3B-Looped](https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped) | Apache-2.0 | Qwen3.6-35B-A3B | 12 to 27 | 1 to 3 (3) | `adapter_model.safetensors`, `adapter_config.json`, `train_meta.json`, `router_weights.safetensors` |
| [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | MIT | Qwen4-35B-A3B | 12 to 27 | 1 to 3 (3) | `ckpt_best_alesha_v3.safetensors` and its JSON file |
| [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) (LoopUS) | Apache-2.0 | Qwen4-35B-A3B | 12 to 27 | 1 to 4 (3) | `loopus_adapter.pt`, `adapter_config.json` |

The adapters work with the NVFP4, BF16 and GGUF checkpoints of their model. The Flash-Next adapter does not fit GGUF
Flash-Next files with half of the experts (the Coder files).

| Option | Default | Effect |
|---|---|---|
| `--loop-adapter` | none | A `.safetensors` file (with its JSON file next to it), a folder of the adapter repository, or its Hugging Face model ID. |
| `--loop-passes` | the adapter's default | The passes of the core layers (1: the model as it is). |

The 27B model on four GPUs with 3 passes:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-27B \
  --gpus 0,1,2,3
```

Qwen3.6-35B-A3B on one GPU with 3 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --loop-adapter SV212/Qwen3.6-35B-A3B-Looped \
  --draft-model mtp \
  --gpus 0
```

Flash-Next on four GPUs with 2 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.8-Flash-Next-FP4-Local \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-Flash-Next \
  --draft-model mtp \
  --gpus 0,1,2,3
```

In the panel, download the adapter on the **Models** page (**Loop adapter**). Then, on the **Start** page, **Loop
passes** in **Options** offers the passes for the models that an adapter fits, and marks the adapter's default. The
panel does not offer the Qwen4-35B-A3B adapters (see the results below); load them with `--loop-adapter`.

Each adapter takes 0.2 to 0.35 GB on each GPU. The panel's memory plan shows the KV cache size before the start.

### Speed and KV cache

Output tokens per second of all streams together, with a prompt of 2,000 tokens and 256 output tokens.

Qwen3.8-27B QUASAR NVFP4, one V100 at 300 W:

| Passes | Drafter | 1 stream | 4 streams | KV cache tokens |
|---:|---|---:|---:|---:|
| 1 | MTP | 91 | 259 | 245,584 |
| 2 | MTP | 75 | 223 | 164,720 |
| 3 | MTP | 62 | 168 | 122,160 |
| 4 | MTP | 60 | 152 | 94,368 |
| 1 | DFlash2 | 97 | 226 | 149,856 |
| 3 | DFlash2 | 65 | 146 | 52,016 |

Qwen3.8 Flash-Next FP4-Local, four V100 GPUs at 250 W, MTP drafter:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 183 | 464 | 2,120,336 |
| 2 | 117 | 294 | 1,474,688 |
| 3 | 79 | 228 | 1,159,200 |

Qwen3.6-35B-A3B NVFP4, one V100 at 300 W, MTP drafter:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 214 | 533 | 669,952 |
| 3 | 111 | 260 | 325,408 |

Prompt reading slows down by about as much: the 27B on one GPU reads a prompt of 32,000 tokens at 1,141 tokens/s with
1 pass and 779 with 3 passes.

### Results

The gain is on hard tasks with a reply limit. AIME 2025 (30 problems), thinking on, replies of up to 16,384 tokens,
one reply for each problem, MTP drafter:

| Model | GPUs (streams) | Passes | Solved | Mean reply length (tokens) | Replies cut at the limit |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B QUASAR NVFP4 | 1 (4) | 1 | 15 | 10,781 | 15 |
| | | 3 | 26 | 7,432 | 4 |
| Qwen3.8 Flash-Next FP4-Local | 4 (8) | 1 | 19 | 10,038 | 11 |
| | | 2 | 24 | 7,825 | 6 |
| Qwen3.6-35B-A3B NVFP4 | 1 (4) | 1 | 4 | 16,210 | 26 |
| | | 3 | 13 | 10,086 | 10 |

- GGUF: Qwen3.6-35B-A3B UD-Q4_K_XL solved 14 with 3 passes (1 pass: 3) with 35 % fewer tokens; Qwen3.8-27B
  UD-Q4_K_M solved 18 (1 pass: 16) with 21 % fewer tokens.
- With the 27B and Flash-Next, the 30 problems took about the same time with and without the loop: shorter replies,
  slower tokens.
- On easy tasks there is no gain. On the first 60 problems of GSM8K, the 27B solved 59 with 1 pass (333 tokens on
  average) and 58 with 3 passes (315 tokens).
- An independent test of the 27B adapter on AIME 2025:
  [NInfer](https://github.com/iamwavecut/ninfer-all/blob/master/docs/looped-qwen.md).
- Qwen4-35B-A3B: no gain. With `sliderforthewin/Looped-Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-NVFP4`, AIME 2025
  with replies of up to 16,384 tokens and no drafter gave 25 solved with 1 pass, 22 with 2 passes and 21 with 3
  passes. With the adapter author's own test method (8 suites, 681 problems, `Qwen/Qwen4-35B-A3B-FP8`), 3 passes
  solved 576 and 1 pass 584, with 2.5 % more tokens.

## Download models in advance

To download the models that the panel and the engine use:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
```

The drafter:

```bash
~/seventy-env/bin/hf download incoai/Qwen3.8-27B-DFlash2
```

These commands use the Hugging Face cache. The output ends with `path:` and the downloaded folder, which you can also
give to the engine.

To keep a model in a folder of your choice:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --local-dir "$HOME/models/seventy/qwen-27b" &&
~/seventy-env/bin/seventy engine \
  --model "$HOME/models/seventy/qwen-27b" \
  --gpus 0
```

## GGUF checkpoints

seventy reads the GGUF files of llama.cpp for `qwen35` (Qwen3.8-27B and dense Qwen3.5 models), `qwen35moe`
(Qwen3.6-35B-A3B) and `qwen4exp` (Qwen3.8 Flash-Next, also with pruned experts such as
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, and Qwen4-35B-A3B). Block formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4 (the
`MXFP4_MOE` variants), F32, F16 and BF16.

- The weights stay in their GGUF blocks, so they take about the size of the files on the GPUs. A block-quantized
  embedding table stays in host memory. `--expert-offload` works as with NVFP4 experts.
- `--draft-model mtp` uses the MTP layer in the model file if it has one (for example unsloth's 27B files and
  empero-ai's 35B-A3B files), else an MTP file (`mtp-*.gguf`) in the same folder or in its `MTP` subfolder.
- Images and videos need the vision projector file (`mmproj-*.gguf`) in the model folder. Without it, the model
  reads text only.
- A GGUF model folder holds all shards of one variant, plus the `config.json` and the tokenizer files of the Hugging
  Face model (for Qwen4 models, also `encoding_qwen4.py` and the `tokenizer-compat` folder).

In the panel, on **Models**, enter the repository, select **Check**, choose a variant and select **Download**. The
variant list gives the size of each variant on the GPUs and in host memory, and on how many of your GPUs it fits. The
panel downloads the variant, the configuration and tokenizer files, and an MTP file when the variant has no MTP layer,
and makes the model folder. **Recommended models** has GGUF models with a one-click download.

Without the panel, for example `unsloth/Qwen3.8-27B-GGUF` (variant UD-Q4_K_M, 16.6 GB, with its MTP layer):

1. Download the GGUF file and its vision projector file into a new folder (without `mmproj-F16.gguf`, the model reads
   text only):

   ```bash
   ~/seventy-env/bin/hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf mmproj-F16.gguf \
     --local-dir "$HOME/models/seventy/qwen3.8-27b-gguf"
   ```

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

Set `HF_ENDPOINT` before you start a download, the panel or the engine. Enter your mirror's full URL when prompted:

```bash
read -r -p 'Hugging Face mirror URL: ' HF_ENDPOINT
export HF_ENDPOINT
```

This applies to programs started from that shell. For the systemd service, add an `Environment=` line to the
`[Service]` section.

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

Configure your client with the GPU machine's address, port **8000**, the `/v1` base path and the same API key
(`Authorization: Bearer` header).

The panel's `--host 0.0.0.0` does not open the engine API to the network.

## Run the panel as a service

First start the engine once through the panel, so that the panel has settings to restore. Stop the foreground panel
with **Ctrl+C**.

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

For access from another computer, change the `ExecStart` line to:

```ini
ExecStart=%h/seventy-env/bin/seventy panel --host 0.0.0.0
```

Start it now, and at boot without a login:

```bash
systemctl --user daemon-reload &&
systemctl --user enable --now seventy.service &&
sudo loginctl enable-linger "$USER"
```

The panel starts the engine with the last good settings. The service log shows the panel's URL (with the token, if
you added `--require-token`):

```bash
journalctl --user -u seventy.service -b -n 50 --no-pager
```

| Action | Command |
| --- | --- |
| Show status | `systemctl --user status seventy.service` |
| Follow logs | `journalctl --user -u seventy.service -f` |
| Stop the panel and its engine | `systemctl --user stop seventy.service` |
| Restart the panel and its engine | `systemctl --user restart seventy.service` |
| Stop and disable automatic startup | `systemctl --user disable --now seventy.service` |

After you edit the service file:

```bash
systemctl --user daemon-reload &&
systemctl --user restart seventy.service
```
