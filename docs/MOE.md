# Mixture-of-experts models

seventy serves three mixture-of-experts models:

- Qwen3.6-35B-A3B (`Qwen3_5MoeForConditionalGeneration`): 256 experts, 8 per token, 3B active parameters.
- Qwen3.8 Flash-Next (`Qwen4ExpForConditionalGeneration`): 512 experts, 10 per token.
- Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`): the Flash-Next architecture with 256 experts, 8 per token,
  3B active parameters.

The **Models** page of the panel has recommended checkpoints with a one-click download. Every option of this page is
also in **Options** on the **Start** page. The commands below use the environment of the
[quickstart](../README.md#quickstart).

## Checkpoints

| Model | Checkpoint | Format |
|---|---|---|
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ModelOpt: routed experts NVFP4, attention, Gated DeltaNet and shared experts MXFP8, n-gram table NVFP4; 95 GiB with all 512 experts |
| Qwen3.8 Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF, all 512 experts |
| Qwen3.8 Flash-Next Coder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF, 256 of the 512 experts of each layer |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | BF16; the n-gram table (41 GB) in host memory; 3 or 4 GPUs of 32 GB |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | routed experts in block-scaled FP8, the n-gram table FP8 in host memory (20.5 GB), the rest BF16; the GPUs keep the experts in FP16, so it needs the GPU memory of the BF16 checkpoint |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` | ModelOpt: routed experts NVFP4, the n-gram table FP8 in host memory (20.5 GB), the rest BF16; 26.4 GB on the GPUs: one 32 GB GPU (327,000 KV tokens, 539,000 with `--dense-q8`), or 2 or more |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-Dflash2` | DFlash2 drafter (BF16, 0.8 GB) for the Qwen4-35B-A3B checkpoints |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) | GGUF with the MTP layer in a separate file; 39.2 GB with the MTP and vision projector files, of which the n-gram table (11.5 GB) is in host memory; 1 GPU |
| Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | ModelOpt: routed and shared experts and the output head NVFP4, attention and Gated DeltaNet FP8, the MTP layer BF16; 23.5 GB |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (UD-Q4_K_M, UD-Q4_K_XL, MXFP4_MOE) | GGUF with the MTP layer in the file |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | GGUF with the MTP layer in the file; 21.7 GB |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill` | BF16, 3 or more 32 GB GPUs |

The empero-ai checkpoints are Qwen3.6-35B-A3B distilled from Qwen3.8.

## Qwen4-35B-A3B

The panel's recommended Qwen4 model is unsloth's UD-Q4_K_XL GGUF: one 32 GB GPU and 12 GB of free host memory.
`RadixArk/Qwen4-35B-A3B-NVFP4` also runs on one 32 GB GPU. The BF16 and FP8 checkpoints need 3 or 4 GPUs of 32 GB.

The NVFP4 checkpoint on one GPU with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --draft-model RadixArk/Qwen4-35B-A3B-Dflash2 --gpus 0
```

The FP8 checkpoint on 4 GPUs with the MTP drafter:

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B-FP8 --gpus 0,1,2,3 --draft-model mtp
```

The BF16 checkpoint on 4 GPUs with the MTP drafter:

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B --gpus 0,1,2,3 --draft-model mtp
```

### The n-gram table

The GPUs never hold the n-gram table. `--ngram-table` (panel: **N-gram table** in **Options**) sets how they read it:

| Mode | Host memory | Effect |
|---|---|---|
| `preload` | the whole table, pinned | Read once when the model loads. The fastest. |
| `mapped` | the rows in use, in the page cache | Each step reads its rows from the model file. The system gives the memory back when other programs need it. |
| `stream` | almost none | Each step reads its rows from the model file, and the system does not keep them. The slowest; a fast NVMe disk helps. |
| `auto` (default) | | `preload` when the table takes at most half of the free host memory, else `mapped`. |

With `mapped` or `stream`, keep the model on a local disk. A network disk makes every step wait.

### The GGUF model without the panel

Make the model folder (`./qwen4-gguf/UD-Q4_K_XL`, 39.2 GB):

1. Download the UD-Q4_K_XL files (36.2 GB) into the `UD-Q4_K_XL` folder:

   ```bash
   ~/seventy-env/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir ./qwen4-gguf
   ```

2. Download the vision projector file (0.9 GB) and the MTP file (2.0 GB, into the `MTP` subfolder) into the same
   folder:

   ```bash
   ~/seventy-env/bin/hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
     --local-dir ./qwen4-gguf/UD-Q4_K_XL
   ```

3. Download the configuration, the chat encoding, the tokenizer and the image settings of the Hugging Face model
   into the same folder:

   ```bash
   ~/seventy-env/bin/hf download Qwen/Qwen4-35B-A3B config.json generation_config.json encoding_qwen4.py \
     tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json preprocessor_config.json \
     video_preprocessor_config.json --local-dir ./qwen4-gguf/UD-Q4_K_XL
   ```

4. Start the engine on one GPU with the MTP drafter:

   ```bash
   ~/seventy-env/bin/seventy engine --model ./qwen4-gguf/UD-Q4_K_XL --gpus 0 --draft-model mtp
   ```

You can run each download again: `hf download` skips the files that it has.

### DFlash2 or MTP

`RadixArk/Qwen4-35B-A3B-Dflash2` drafts a block of 7 tokens. It is faster than the MTP layer for code and math, and
slower for chat, tool calls and other languages. When it is downloaded, the panel selects it by default only for
`RadixArk/Qwen4-35B-A3B-NVFP4`; for the other Qwen4 checkpoints it selects the MTP layer.

Tokens per second of 4 streams (DFlash2 / MTP), seventy 1.9.2, the model's sampling settings, 32 prompts of each
kind, thinking off unless noted:

| Prompts | NVFP4, 4 GPUs (250 W) | NVFP4, 1 GPU (300 W) | UD-Q4_K_XL GGUF, 1 GPU (300 W) |
|---|---|---|---|
| Code (HumanEval) | 539 / 409 | 361 / 304 | 381 / 348 |
| Code (HumanEval), thinking on | 524 / 397 | 333 / 304 | 353 / 351 |
| Tool calls (BFCL) | 257 / 290 | 152 / 198 | 173 / 237 |
| Stories (WritingPrompts) | 256 / 310 | 154 / 250 | 160 / 283 |
| Turkish, Portuguese, Yoruba (Aya) | 263 / 311 | 154 / 256 | 165 / 288 |
| Arabic, Chinese, Telugu (Aya) | 290 / 331 | 184 / 270 | 188 / 310 |

Tokens per second of all streams, 2,000 tokens of context, 256 tokens per request, thinking off, greedy decoding,
mean of two runs:

| Checkpoint | GPUs | Drafter | 1 stream | 4 streams | 8 streams |
|---|---|---|---:|---:|---:|
| UD-Q4_K_XL GGUF | 1 (300 W) | MTP (3 drafts) | 162 | 415 | 557 |
| UD-Q4_K_XL GGUF | 1 (300 W) | DFlash2 | 199 | 427 | 590 |
| NVFP4 | 1 (300 W) | DFlash2 | 151 | 386 | 573 |
| NVFP4, `--dense-q8` | 1 (300 W) | DFlash2 | 172 | 384 | 546 |
| NVFP4 | 4 (250 W) | DFlash2 | 185 | 396 | 604 |
| FP8 | 4 (250 W) | MTP (3 drafts) | 155 | 369 | 498 |
| BF16 | 4 (250 W) | MTP (3 drafts) | 156 | 376 | 496 |

Prompt reading speed stays almost constant with prompt length: on one GPU (300 W) with the GGUF model, about 4,800
tokens/s at 8,000 tokens and 4,300 tokens/s at 200,000 tokens.

## Qwen3.8 Flash-Next

Flash-Next is trained for 262,144 tokens. `--yarn-factor 2` doubles the context (it applies to every request, short
ones too):

```bash
~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --yarn-factor 2 --max-model-len 524288
```

On 4 GPUs, the two GPUs that share a KV head keep half of its tokens each, so the KV cache holds about 1.8 times the
tokens. `SEVENTY_KV_SPLIT=0` turns this off.

### The GGUF model without the panel

The ISTA files have no MTP layer. For `--draft-model mtp`, put the MTP file of `ggml-org/Qwen3.8-Flash-Next-GGUF`
(`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, 4.1 GB) in the model folder. The panel's **Check** of an ISTA repository offers
this file.

Make the model folder (`./flash-next-gguf/IQ3_XXS`, about 80 GB):

1. Download the IQ3_XXS files (75.8 GB) into the `IQ3_XXS` folder:

   ```bash
   ~/seventy-env/bin/hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_XXS/*" \
     --local-dir ./flash-next-gguf
   ```

2. Download the vision projector file (0.9 GB) and the configuration, the tokenizer and the image settings of the
   Hugging Face model into the same folder (without the projector file, the model reads text only):

   ```bash
   ~/seventy-env/bin/hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF mmproj-Qwen3.8-Flash-Next-BF16.gguf \
     --local-dir ./flash-next-gguf/IQ3_XXS
   ```

   ```bash
   ~/seventy-env/bin/hf download nvidia/Qwen3.8-Flash-Next-FP4-Local config.json generation_config.json \
     tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json \
     video_preprocessor_config.json --local-dir ./flash-next-gguf/IQ3_XXS
   ```

3. For MTP, download the MTP file into the same folder (4.1 GB):

   ```bash
   ~/seventy-env/bin/hf download ggml-org/Qwen3.8-Flash-Next-GGUF mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
     --local-dir ./flash-next-gguf/IQ3_XXS
   ```

4. Start the engine on 4 GPUs with MTP:

   ```bash
   ~/seventy-env/bin/seventy engine --model ./flash-next-gguf/IQ3_XXS --gpus 0,1,2,3 --draft-model mtp
   ```

   Or without MTP (step 3 not needed):

   ```bash
   ~/seventy-env/bin/seventy engine --model ./flash-next-gguf/IQ3_XXS --gpus 0,1,2,3
   ```

You can run each download again: `hf download` skips the files that it has. The engine reads all GGUF files (about
80 GB) at each start; from the page cache, loading takes about 2 minutes.

## Experts in host memory

`--expert-offload F` keeps the share F of each GPU's routed experts (NVFP4 or GGUF) in host memory. This frees GPU
memory for the KV cache, or runs a model on GPUs that cannot hold all of its experts. The MTP layer's experts stay on
the GPUs.

- The most used experts stay on the GPUs, by an expert profile. Flash-Next and the Flash-Next Coder have built-in
  profiles.
- Each step copies the experts that it needs from host memory over PCIe, and each layer waits for the GPU with the
  most misses. Decoding gets slower as the share grows. Flash-Next on four 16 GB GPUs needs about 60 % of its experts
  in host memory.
- `--expert-profile FILE` places the experts by FILE and adds the counts of the run to FILE when the engine stops.
  Run once without offload to learn the profile of your work, then use it with offload:

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
    --expert-profile ~/fn-experts.json
  ```

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
    --expert-offload 0.25 --expert-profile ~/fn-experts.json
  ```

## Limits

- Experts in host memory are copied to the GPU when a step needs them. seventy does not compute them on the CPU.
- Flash-Next has no DFlash2 drafter; it drafts with its MTP layer.
- seventy does not read AWQ or AutoRound INT4 checkpoints, or compressed-tensors checkpoints in the
  `mixed-precision` format (NVFP4 experts with FP8 attention).
- MXFP8 weights (Flash-Next attention, Gated DeltaNet and shared experts) are kept as FP8 with one scale per row,
  which rounds a few of the smallest values. `SEVENTY_MXFP8_ROWS=0` keeps them in FP16 (exact, twice the memory).
