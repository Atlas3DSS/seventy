# Mixture-of-experts models

seventy serves three mixture-of-experts models: Qwen3.6-35B-A3B (the architecture
`Qwen3_5MoeForConditionalGeneration`: 256 experts, 8 per token, 3B active parameters), Qwen3.8 Flash-Next
(`Qwen4ExpForConditionalGeneration`: 512 experts, 10 per token) and Qwen4-35B-A3B
(`Qwen4MoeForConditionalGeneration`: the Flash-Next architecture with 256 experts, 8 per token, a hidden size of
2048 and 3B active parameters). This page gives the checkpoints, what seventy does with them, and its limits. The
control panel has recommended checkpoints on its **Models** page, starts them with their MTP layer as the drafter,
and has every option of this page in **Options** on its **Start** page (experts in host memory, the expert profile,
YaRN).

## The checkpoints

| Model | Checkpoint | Format |
|---|---|---|
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ModelOpt: routed experts NVFP4 trained with quantization-aware distillation, attention, Gated DeltaNet and shared experts MXFP8, n-gram table NVFP4; 95 GiB with all 512 experts |
| Qwen3.8 Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF, all 512 experts |
| Qwen3.8 Flash-Next Coder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF, 256 of the 512 experts of each layer |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | BF16; the n-gram table (41 GB) in host memory; on 3 or 4 GPUs of 32 GB |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | routed experts in block-scaled FP8 (128 x 128 blocks), the n-gram table FP8 in host memory (20.5 GB), the rest BF16; the GPUs keep the experts in FP16, so it needs the GPU memory of the BF16 checkpoint |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` | ModelOpt mixed precision: routed experts NVFP4, the n-gram table FP8 in host memory (20.5 GB), the rest BF16; 26.4 GB on the GPUs: one 32 GB GPU (327,000 KV tokens, 539,000 with `--dense-q8`), or 2 or more |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-Dflash2` | DFlash2 drafter (BF16, 0.8 GB) for any Qwen4-35B-A3B checkpoint above: faster than the MTP layer for code and math, slower for chat, tool calls and other languages |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) | GGUF with the MTP layer in a separate file; 39.2 GB with the MTP and vision projector files, of which the n-gram table (11.5 GB) is in host memory; on 1 GPU |
| Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | ModelOpt mixed precision: routed and shared experts and the output head NVFP4, attention and Gated DeltaNet FP8, the MTP layer BF16; 23.5 GB |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (UD-Q4_K_M, UD-Q4_K_XL, MXFP4_MOE) | GGUF with the MTP layer in the file |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | GGUF with the MTP layer in the file; 21.7 GB |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill` | BF16, on 3 or more 32 GB GPUs |

The empero-ai checkpoints are Qwen3.6-35B-A3B distilled from Qwen3.8, so their repository names say 3.8.

## What seventy does

- The MoE MLP (`seventy/model/moe.py`): the router (softmax over all experts, top k, the k weights renormalized),
  the routed experts split over the GPUs (expert parallel: each GPU keeps a part of the experts) and the shared
  expert split like a dense MLP. The partial sums meet in the all-reduce after the MLP.
- MoE kernels. Up to 64 tokens (decode and speculative verify, in CUDA graphs, no host synchronization): one FP16
  product gives the router logits and the shared expert's gate logit, the top k (`csrc/moe.cu`, one warp per
  token), a plan that sorts each GPU's (token, expert) pairs on the GPU, the grouped expert products, and
  `moe_finish` (the gated shared expert plus the token's picks). Prefill: the same products over a plan built with
  PyTorch, on rows for this GPU's pairs only. NVFP4 experts are repacked at load for the tensor cores
  (`seventy_moe_mma` in `csrc/nvfp4_gemm.cu`); FP16 experts (BF16 checkpoints) use `seventy_moe_gemm` and, in
  prefill, cuBLAS per expert. GGUF experts stay in their blocks (see
  [GGUF checkpoints](ADVANCED.md#gguf-checkpoints)).
- Checkpoint formats (`seventy/checkpoint.py`): ModelOpt NVFP4 (with CSF-coded block scales), FP8 with one scale per
  tensor or row (kept as FP8 for the FP8 GEMM), MXFP8 (kept as FP8 with one scale per row, see below), block-scaled
  FP8 (`weight_scale_inv`, one scale per block of 128 x 128: FP16 on the GPUs), the fused experts of BF16
  checkpoints, and GGUF.
- 1, 2, 3 and 4 GPUs. With 2 KV heads and 3 or 4 GPUs, the GPUs share each KV head (`seventy/split.py`).
- The KV split (Flash-Next on 4 GPUs): the two GPUs that share a KV head keep half of its tokens each (even and odd
  cache slots), so the KV cache holds about 1.8 times the tokens. Each GPU attends over its half of every query's
  selected positions for all 12 query heads of the KV head, and one kernel sends the partner's 6 heads over NVLink
  and merges the two halves (`seventy_ar_attn_merge` in `csrc/allreduce.cu`; without the peer-to-peer all-reduce,
  NCCL). A QSA selection always puts the positions of each parity at entries of the same parity, so each GPU reads
  only its own entries. The pooled indexer keys stay on every GPU. `SEVENTY_KV_SPLIT=0` turns the split off.
- The MTP drafter (`--draft-model mtp`) for all three models (`seventy/model/mtp.py`, and `seventy/model/mtp_exp.py`
  for the MTP layer of Flash-Next and Qwen4, which works on hyper-connection streams). Qwen4 drafts 3 tokens per
  step by default: its fourth draft is accepted too seldom to pay for its verify row. The norm of the MTP input
  streams is one over all streams for Qwen4 and one per stream for Flash-Next, the choice whose drafts are accepted
  more often for each model.
- The Qwen4-Exp text model of Flash-Next and Qwen4 (`seventy/model/qwen4_exp.py`): hyper-connections
  (`csrc/hyper.cu`), the n-gram embeddings (PLE: `csrc/ple.cu`, hashing, the table rows read from pinned host memory
  in their NVFP4, GGUF, FP8 or BF16 format, the convolution and its state), the QSA indexer and sparse attention
  (`csrc/qsa.cu`), the sigmoid gate of its Gated DeltaNet layers.
  - QSA: the indexer queries and raw keys come from one product and one kernel; a block of 4 tokens gets its pooled
    key when it completes. The raw keys are not kept per token: the step's own and a ring of the last 32 per sequence
    and layer give the pooled keys (a block that rejected drafts completed is pooled again from the right keys).
    Decode selects with a score kernel and a top-k kernel; prefill scores the blocks with one tensor-core kernel
    (`seventy_qsa_prefill_scores`). The sparse attention kernel reads each query's selected positions in chunks from
    the paged cache.
  - Speculative verify: the Gated DeltaNet and PLE states wait for the accepted rows (`commit`).
  - Prefill on several GPUs (steps of at least 256 rows, `SEVENTY_SP_ROWS`) splits the hyper-connection streams by
    rows over the GPUs (sequence parallel, `_forward_sp`): each GPU runs the hyper-connections, injections and PLE
    gates of its share of the rows. A block's input is all-gathered and its partial sums reduce-scattered (the same
    NCCL traffic as the all-reduce).
- YaRN (`seventy/rope.py`): checkpoints whose config has YaRN rope parameters load with their longer context, and
  `--yarn-factor` applies YaRN to a checkpoint without it. Flash-Next is trained for 262,144 tokens. For example:

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --yarn-factor 2 --max-model-len 524288
  ```

  YaRN applies to every request, short ones too.

- GGUF checkpoints of Flash-Next and Qwen4 (llama.cpp's `qwen4exp`, for example
  `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, its expert-pruned Coder release with 256 of the 512 experts of each
  layer, and `unsloth/Qwen4-35B-A3B-GGUF`): see
  [GGUF checkpoints](ADVANCED.md#gguf-checkpoints) for the formats, what stays in GGUF blocks and the folder. The
  PLE n-gram table stays in its blocks in pinned host memory (`seventy_gguf_gather`). The loader undoes llama.cpp's
  converter: norm weights stored as 1 + w, A_log as -exp(A_log), the Gated DeltaNet value heads in tile-major order,
  the indexer projection in two parts. The expert count comes from the GGUF file (the Coder keeps the
  `config.json` of the full model).

  The ISTA files have no MTP layer. llama.cpp keeps the MTP layer of Flash-Next in a separate file (its `nextn`
  layer), for example `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` from `ggml-org/Qwen3.8-Flash-Next-GGUF` (4.1 GB). With
  that file in the same folder, `--draft-model mtp` works. The loader uses the MTP file's layer only (the drafter
  uses the main file's embedding and output head). The panel's **Check** of an ISTA repository offers this file.

  Without the panel, make the folder (`./flash-next-gguf/IQ3_XXS`, about 80 GB):

  1. Download the IQ3_XXS files (75.8 GB). They go into the `IQ3_XXS` folder of the repository:

     ```bash
     hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_XXS/*" --local-dir ./flash-next-gguf
     ```

  2. Download the vision projector file (0.9 GB) and the configuration, the tokenizer and the image settings of the
     Hugging Face model into the same folder (without the projector file, the model reads text only):

     ```bash
     hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF mmproj-Qwen3.8-Flash-Next-BF16.gguf \
       --local-dir ./flash-next-gguf/IQ3_XXS
     ```

     ```bash
     hf download nvidia/Qwen3.8-Flash-Next-FP4-Local config.json generation_config.json tokenizer.json \
       tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json \
       video_preprocessor_config.json --local-dir ./flash-next-gguf/IQ3_XXS
     ```

  3. For MTP, download the MTP file into the same folder (4.1 GB):

     ```bash
     hf download ggml-org/Qwen3.8-Flash-Next-GGUF mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
       --local-dir ./flash-next-gguf/IQ3_XXS
     ```

  4. Start the engine on 4 GPUs, with MTP:

     ```bash
     seventy engine --model ./flash-next-gguf/IQ3_XXS --gpus 0,1,2,3 --draft-model mtp
     ```

     Or without MTP (no step 3 needed):

     ```bash
     seventy engine --model ./flash-next-gguf/IQ3_XXS --gpus 0,1,2,3
     ```

  You can run each download again: `hf download` skips the files that it has. At each start, the engine reads all
  of the GGUF files (about 80 GB); when they are in the page cache, loading takes about 2 minutes.

## Qwen4-35B-A3B

The control panel has unsloth's UD-Q4_K_XL GGUF in **Recommended models**: one GPU of 32 GB and 12 GB of free host
memory. The BF16 and FP8 checkpoints need 3 or 4 GPUs of 32 GB (72.7 GB of weights on the GPUs; their n-gram table
stays in host memory).

The GPUs never hold the n-gram table. `--ngram-table` (panel: **N-gram table** in **Options**) sets how they reach it:

| Mode | Host memory | Effect |
|---|---|---|
| `preload` | the whole table, pinned | The table is read once when the model loads; the GPUs read its rows directly. The fastest. |
| `mapped` | the rows in use, in the page cache | Each step reads its rows from the model file. The system keeps the rows in its page cache while memory is free and gives the memory back when other programs need it. |
| `stream` | almost none | Each step reads its rows from the model file, and the system does not keep them. The slowest; a fast NVMe disk helps. |
| `auto` (default) | | `preload` when the table takes at most half of the free host memory, else `mapped`. |

With `mapped` or `stream`, keep the model on a local disk: a network disk makes every step wait for it.

To start the FP8 checkpoint on 4 GPUs with the MTP drafter:

```bash
seventy engine --model Qwen/Qwen4-35B-A3B-FP8 --gpus 0,1,2,3 --draft-model mtp
```

The BF16 checkpoint on 4 GPUs with the MTP drafter:

```bash
seventy engine --model Qwen/Qwen4-35B-A3B --gpus 0,1,2,3 --draft-model mtp
```

Without the panel, make the folder of the GGUF model (`./qwen4-gguf/UD-Q4_K_XL`, 39.2 GB):

1. Download the UD-Q4_K_XL files (36.2 GB). They go into the `UD-Q4_K_XL` folder of the repository:

   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir ./qwen4-gguf
   ```

2. Download the vision projector file (0.9 GB) and the MTP file (2.0 GB) into the same folder (the MTP file goes into
   its `MTP` subfolder, where seventy also looks for it):

   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
     --local-dir ./qwen4-gguf/UD-Q4_K_XL
   ```

3. Download the configuration, the chat encoding, the tokenizer and the image settings of the Hugging Face model
   into the same folder:

   ```bash
   hf download Qwen/Qwen4-35B-A3B config.json generation_config.json encoding_qwen4.py \
     tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json preprocessor_config.json \
     video_preprocessor_config.json --local-dir ./qwen4-gguf/UD-Q4_K_XL
   ```

4. Start the engine on one GPU with the MTP drafter:

   ```bash
   seventy engine --model ./qwen4-gguf/UD-Q4_K_XL --gpus 0 --draft-model mtp
   ```

You can run each download again: `hf download` skips the files that it has.

The DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2` drafts a block of 7 tokens. It reads the target layers 19,
23, 27, 31 and 35 as the mixed input that the attention of the next layer reads (one hidden-size vector per token,
not the four streams). Start it with `--draft-model RadixArk/Qwen4-35B-A3B-Dflash2`. When it is on the machine, the
control panel selects it by default only for `RadixArk/Qwen4-35B-A3B-NVFP4`, the target that its model card names; for
the other Qwen4 checkpoints it selects the MTP layer.

The drafter is faster than the MTP layer for code and math, and slower for chat, tool calls and other languages. Its
own card gives 4.5 to 5.5 tokens per verify step on HumanEval, MBPP, GSM8K and MATH-500, and 2.8 on MT-Bench. Tokens
per second of 4 streams on the test machine with seventy 1.9.2 (DFlash2 / MTP), with the model's own sampling settings
(temperature 1.0, top_k 20, top_p 0.95), 32 prompts of each kind, thinking off unless noted:

| Prompts | NVFP4, 4 GPUs (250 W) | NVFP4, 1 GPU (300 W) | UD-Q4_K_XL GGUF, 1 GPU (300 W) |
|---|---|---|---|
| Code (HumanEval) | 539 / 409 | 361 / 304 | 381 / 348 |
| Code (HumanEval), thinking on | 524 / 397 | 333 / 304 | 353 / 351 |
| Tool calls (BFCL) | 257 / 290 | 152 / 198 | 173 / 237 |
| Stories (WritingPrompts) | 256 / 310 | 154 / 250 | 160 / 283 |
| Turkish, Portuguese, Yoruba (Aya) | 263 / 311 | 154 / 256 | 165 / 288 |
| Arabic, Chinese, Telugu (Aya) | 290 / 331 | 184 / 270 | 188 / 310 |

Speed on the test machine, 2,000 tokens of context, 256 tokens per request (original code and prose), thinking off,
greedy decoding; tokens per second of all streams, the mean of two runs:

| Checkpoint | GPUs | Drafter | 1 stream | 4 streams | 8 streams |
|---|---|---|---:|---:|---:|
| UD-Q4_K_XL GGUF | 1 (300 W) | MTP (3 drafts) | 162 | 415 | 557 |
| UD-Q4_K_XL GGUF | 1 (300 W) | DFlash2 | 199 | 427 | 590 |
| NVFP4 | 1 (300 W) | DFlash2 | 151 | 386 | 573 |
| NVFP4, `--dense-q8` | 1 (300 W) | DFlash2 | 172 | 384 | 546 |
| NVFP4 | 4 (250 W) | DFlash2 | 185 | 396 | 604 |
| FP8 | 4 (250 W) | MTP (3 drafts) | 155 | 369 | 498 |
| BF16 | 4 (250 W) | MTP (3 drafts) | 156 | 376 | 496 |

The drafter's acceptance depends on the text: with the NVFP4 checkpoint on 4 GPUs, 7.7 tokens per step when the
reply copies the prompt, 6.3 for a short math problem and 5.8 for code.

The prompt attention of Qwen4 is sparse (each query attends to 2,048 selected positions), so long prompts read at
an almost constant speed: on one GPU (300 W) with the GGUF model, 8,000 tokens at about 4,800 tokens/s and 200,000
tokens at about 4,300 tokens/s.

## Experts in host memory

Expert offload (`--expert-offload F`) keeps that share of each GPU's routed experts in pinned host memory, for NVFP4
and GGUF experts. It frees GPU memory for the KV cache, or lets a model run on GPUs that cannot hold all its experts.
The MTP layer's experts stay on the GPU.

- Placement: the most used experts stay in GPU memory, by an expert profile. Flash-Next and the Flash-Next Coder have
  built-in profiles (`seventy/profiles/`).
- Cache: 8 GPU slots per layer and GPU (`SEVENTY_EXPERT_POOL`, out of the GPU share) take turns holding the other
  experts. The plan kernel of each decode step gives an expert in host memory the least recently used slot that
  the step does not use, and copies it from host memory in the same kernel. The expert products read every expert
  through pointer tables. All of it runs on the GPU, in the CUDA graphs.
- Prefill: before each layer's expert products, its experts in host memory are copied into one of two GPU banks
  on a copy stream, while the layer before computes (`PrefillStage`).
- NUMA: each rank runs on the CPUs of its GPU's NUMA node, so that its pinned host memory is on that node.
- `--expert-profile FILE` places the experts by FILE (when it exists and is for the same model) and adds the
  counts of the run to FILE when the engine stops (each GPU counts its experts' picks on the GPU). For example, a
  first run without offload learns the profile of a workload, and later runs use it:

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --expert-profile ~/fn-experts.json
  ```

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --expert-offload 0.25 --expert-profile ~/fn-experts.json
  ```

Decoding slows down when a step needs experts that are in host memory: each one crosses PCIe, and each layer waits
for the GPU with the most misses. Flash-Next on four 16 GB GPUs needs about 60 % of its experts in host memory.

The MXFP8 weights (attention, Gated DeltaNet and shared experts) are kept as FP8 with one scale per row
(`Checkpoint.mxfp8_rows`): each 32-value block moves by its scale's exponent below the row's largest, which rounds a
few of the smallest values to E4M3 subnormals. `SEVENTY_MXFP8_ROWS=0` keeps them in FP16 instead (exact, twice the
memory).

The experts in host memory are page-locked with `cudaHostRegister` on ordinary memory (`seventy/pinned.py`).
PyTorch's pinned allocator rounds each allocation up to a power of two, which would lock up to twice the RAM that
the experts take.

## Tests

- `tests/test_moe_reference.py` and `tests/test_flash_next_reference.py`: the first layers of the real checkpoints
  against transformers, in FP32 on the CPU.
- `tests/test_flash_next_verify.py`: a speculative verify and commit on the GPU path equal one-by-one decoding.
- `tests/test_moe_kernels.py`, `tests/test_qsa_kernels.py`, `tests/test_rope.py`, `tests/test_checkpoint_formats.py`,
  `tests/test_fp8_linear.py`: the kernels, the formats and YaRN against PyTorch and transformers references.
- `tests/test_qsa_kernels.py` and `tests/test_allreduce.py`: the two halves of a split KV head merge to the attention
  over the whole cache, on one GPU and between peer GPUs (2 and 4 GPUs).
- `tests/test_flash_next_sp.py`: the sequence-parallel prefill on 4 GPUs against the replicated path (logits of the
  prefill and of the decode steps after it).
- `tests/test_moe_kernels.py` and `tests/test_expert_profile.py`: offloaded experts through the cache slots and the
  prefill banks against the per-expert loop, the cache's pointers and slot contents, the use counts, and the
  profile files.

## Limits

- Experts in host memory are copied to the GPU when a step needs them; seventy does not compute them on the CPU.
- Flash-Next drafts with its MTP layer; seventy has no DFlash2 drafter for Flash-Next. Qwen4-35B-A3B has both
  (`RadixArk/Qwen4-35B-A3B-Dflash2`).
- seventy does not read AWQ or AutoRound INT4 checkpoints, or compressed-tensors checkpoints in the
  `mixed-precision` format (NVFP4 experts with FP8 attention).
