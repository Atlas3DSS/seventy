# Mixture-of-experts models

seventy serves two Qwen3.8 mixture-of-experts models: Qwen3.8-35B-A3B (the architecture
`Qwen3_5MoeForConditionalGeneration`: 256 experts, 8 per token, 3B active parameters) and Qwen3.8 Flash-Next
(`Qwen4ExpForConditionalGeneration`: 512 experts, 10 per token). This page gives the checkpoints, what seventy does with them, the results, and what is
not done yet. The control panel has a recommended checkpoint of each on its **Models** page, starts them with their
MTP layer as the drafter, and has every option of this page in **Options** on its **Start** page (experts in host
memory, the expert profile, YaRN).

## The checkpoints

| Model | Checkpoint | Format | Why this one |
|---|---|---|---|
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ModelOpt mixed: routed experts NVFP4 trained with quantization-aware distillation (QAD), attention, Gated DeltaNet and shared experts MXFP8, n-gram table NVFP4 (also QAD), block scales CSF-coded | QAD: GPQA Diamond 91.5 against 92.2 for BF16 and ToolEvalBench 88.7 against 89.4 (nvidia's model card). The smallest checkpoint with all 512 experts (95 GiB). |
| Qwen3.8-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | GGUF: experts and most projections Q4_K, the rest Q6_K, with the MTP layer in the file | The most downloaded Qwen3.8-35B-A3B checkpoint (Qwen publishes no 35B-A3B of Qwen3.8; this one is Qwen3.8 distilled into a 35B-A3B mixture of experts). 21.7 GB: it fits on one 32 GB GPU or two 16 GB GPUs. |
| Qwen3.8-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill` | BF16 (full weights) | The full-weight model, on 3 or more 32 GB GPUs. |

Other Flash-Next checkpoints that were compared:

- `RadixArk/Qwen3.8-Flash-Next-NVFP4`: post-training quantization of the routed experts only (calibration: 128
  news articles); attention, Gated DeltaNet and shared experts stay BF16, so each token reads more bytes; 126 GiB.
- `nvidia/Qwen3.8-Flash-Next-NVFP4`: post-training quantization (ModelOpt), 124 GiB, scores close to FP8.
- `autotrust/Qwen3.8-Flash-Next-E384-FP4-*`: the QAD checkpoint with 384 of the 512 experts kept (80 GiB); it loses
  5 to 9 points on knowledge benchmarks (GPQA, MMLU). The V2 checkpoint is also fine-tuned for security tasks.
- GGUF checkpoints (the most downloaded, for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`): seventy reads
  them (see "GGUF checkpoints of Flash-Next" below); the IQ3_XXS files fit on 3 GPUs without offload.
- AWQ or AutoRound INT4 checkpoints: formats that seventy does not read.

## What seventy has

- The MoE MLP (`seventy/model/moe.py`): the router (softmax over all experts, top k, the k weights renormalized),
  the routed experts split over the GPUs (expert parallel: each GPU keeps a part of the experts) and the shared
  expert split like a dense MLP. The partial sums meet in the all-reduce after the MLP.
- MoE kernels. Up to 64 tokens (decode and speculative verify, in CUDA graphs, no host synchronization): one FP16
  product gives the router logits and the shared expert's gate logit (BF16 weights times a power of two are exact
  in FP16), the top k (`csrc/moe.cu`, one warp per token), a plan that sorts each GPU's (token, expert) pairs on the
  GPU, the grouped expert products, and `moe_finish` (the gated shared expert plus the token's picks). Prefill: the
  same products over a plan built with PyTorch, on rows for this GPU's pairs only. NVFP4 experts are repacked at
  load for the tensor cores (`seventy_moe_mma` in `csrc/nvfp4_gemm.cu`: 64-row slots for prefill, warps splitting
  k for small slots); FP16 experts (BF16 checkpoints) use `seventy_moe_gemm` and, in prefill, cuBLAS per expert.
- Checkpoint formats (`seventy/checkpoint.py`): ModelOpt NVFP4 (with CSF-coded block scales), FP8 with one scale per
  tensor or row (kept as FP8 for the FP8 GEMM), MXFP8 (kept as FP8 with one scale per row, see below), and the
  fused experts of BF16 checkpoints.
- 1, 2, 3 and 4 GPUs. With 2 KV heads and 3 or 4 GPUs, the GPUs share each KV head (`seventy/split.py`).
- The KV split (Flash-Next on 4 GPUs): the two GPUs that share a KV head keep half of its tokens each (even and odd
  cache slots), so the KV cache holds about 1.8 times the tokens. Each GPU attends over its half of every query's
  selected positions for all 12 query heads of the KV head (the GPUs computed all 12 before, for 6 each), and one
  kernel sends the partner's 6 heads over NVLink and merges the two halves (`seventy_ar_attn_merge` in
  `csrc/allreduce.cu`; without the peer-to-peer all-reduce, NCCL). A QSA selection always puts the positions of
  each parity at entries of the same parity, so each GPU reads only its own entries. The pooled indexer keys stay
  on every GPU. `SEVENTY_KV_SPLIT=0` turns the split off.
- The MTP drafter (`--draft-model mtp`) for both models (`seventy/model/mtp.py`, and `seventy/model/mtp_exp.py` for
  Flash-Next's MTP layer, which works on hyper-connection streams).
- The Qwen4-Exp text model (`seventy/model/qwen4_exp.py`): hyper-connections (`csrc/hyper.cu`), the n-gram
  embeddings (PLE: `csrc/ple.cu`, hashing, the table rows read from pinned host memory, the convolution and its
  state), the QSA indexer and sparse attention (`csrc/qsa.cu`), the sigmoid gate of its Gated DeltaNet layers.
  - QSA: the indexer queries and raw keys come from one product and one kernel; a block of 4 tokens gets its pooled
    key when it completes. The raw keys are not kept per token: the step's own and a ring of the last 32 per sequence
    and layer give the pooled keys (a block that rejected drafts completed is pooled again from the right keys).
    Decode selects with a score kernel and a top-k kernel; prefill scores the blocks with cuBLAS. The sparse
    attention kernel reads each query's selected positions in chunks from the paged cache.
  - Speculative verify: the Gated DeltaNet and PLE states wait for the accepted rows (`commit`).
  - Prefill on several GPUs (steps of at least 256 rows, `SEVENTY_SP_ROWS`) splits the hyper-connection streams by
    rows over the GPUs (sequence parallel, `_forward_sp`): each GPU runs the hyper-connections, injections and PLE
    gates of its quarter of the rows, which every GPU ran for all rows before (about a third of a prefill step). A
    block's input is all-gathered and its partial sums reduce-scattered (the same NCCL traffic as the all-reduce).
    Prefill block scores for the selection come from one tensor-core kernel (`seventy_qsa_prefill_scores`, 7 times
    faster than one cuBLAS product per head and the relu and adds).
- YaRN (`seventy/rope.py`): checkpoints whose config has YaRN rope parameters load with their longer context, and
  `--yarn-factor` applies YaRN to a checkpoint without it. Flash-Next is trained for 262,144 tokens; its model card
  gives up to 1,000,000 with YaRN. For example:

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --yarn-factor 2 --max-model-len 524288
  ```

  YaRN applies to every request, short ones too.

- GGUF checkpoints of Flash-Next (llama.cpp's `qwen4exp`, for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`
  and its expert-pruned Coder release with 256 of the 512 experts of each layer): see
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

  2. Download the configuration and the tokenizer of the Hugging Face model into the same folder:

     ```bash
     hf download nvidia/Qwen3.8-Flash-Next-FP4-Local config.json generation_config.json tokenizer.json \
       tokenizer_config.json vocab.json merges.txt chat_template.jinja --local-dir ./flash-next-gguf/IQ3_XXS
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

## Results on 4 x V100-SXM2-32GB (local, 250 W)

The smoke checks of version 1.3.0: greedy and sampled answers, needles at 8K and 30K tokens, an image, 8 identical
greedy requests at the same time, one stream of 512 tokens. All pass. The image check reads the text in lowercase
with Flash-Next (it compares in upper case). The GGUF files have no vision tower, so their runs skip the image check.

| Model | GPUs | Settings | KV tokens | One stream | 8 identical requests |
|---|---:|---|---:|---:|---:|
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` Q4_K_M | 1 | defaults | 754,368 | 98 tok/s | 290 tok/s |
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` Q4_K_M | 1 | `--draft-model mtp` | 582,576 | 133 tok/s | 239 tok/s |
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` Q4_K_M | 2 | `--draft-model mtp` | 3,274,816 | 176 tok/s | 406 tok/s |
| `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` Q4_K_M | 4 | `--draft-model mtp` | 4,378,400 | 208 tok/s | 599 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 4 | defaults | 2,280,288 | 68 tok/s | 383 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 4 | `--draft-model mtp` | 1,791,200 | 131 tok/s | 418 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 4 | `--draft-model mtp --expert-offload 0.1` | 2,167,024 | 120 tok/s | 382 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 4 | `--draft-model mtp --expert-offload 0.25` | 2,746,928 | 92 tok/s | 304 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 3 | defaults | 299,024 | 65 tok/s | 374 tok/s |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 3 | `--draft-model mtp --expert-offload 0.25` | 794,736 | 84 tok/s | 292 tok/s |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ3_XXS with `ggml-org` MTP Q8_0 | 4 | `--draft-model mtp` | 3,230,464 | 92 tok/s | 265 tok/s |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ3_XXS with `ggml-org` MTP Q8_0 | 3 | `--draft-model mtp` | 1,168,432 | 84 tok/s | 259 tok/s |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` IQ1_M with `ggml-org` MTP Q8_0 | 2 | `--draft-model mtp` | 1,249,760 | 64 tok/s | 209 tok/s |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` IQ1_M with `ggml-org` MTP Q8_0 | 4 | `--draft-model mtp` | 4,367,424 | 72 tok/s | 237 tok/s |

"One stream" is an essay of 512 tokens (greedy, thinking off); "8 identical requests" are 8 stories of 300 tokens
at the same time (total tok/s). Both depend on the text: the MTP layer drafts better for some texts than for others.
The README has the speed of the 35B-A3B and of Flash-Next on 4 GPUs at 300 W (bench/sweep.py, 2K to 256K tokens of
context). On three 32 GB GPUs, Flash-Next runs with the default settings (299,024 KV tokens); with MTP and
`--expert-offload 0.25` (the MTP layer's experts stay on the GPU), it holds 794,736 KV tokens.

With `--yarn-factor 2 --max-model-len 524288`, Flash-Next on 4 GPUs (MTP, 1,790,704 KV tokens) finds a needle in a
500,000-token prompt; the prompt takes 130 s.

Expert offload (`--expert-offload F`) keeps that share of each GPU's routed experts in pinned host memory. It frees
GPU memory for the KV cache, or lets a model run on GPUs that cannot hold all its experts. The MTP layer's experts
stay on the GPU. It works like the GPU expert caches of llama.cpp (`--moe-cache-mib`) and 1Cat-vLLM:

- Placement: the most used experts stay in GPU memory, by an expert profile. Flash-Next has a built-in profile
  (`seventy/profiles/`). A router trace of Flash-Next showed a strong skew: per layer, the most used quarter of the
  experts gets 71 % of the picks and the least used quarter 1.4 %.
- Cache: 8 GPU slots per layer and GPU (`SEVENTY_EXPERT_POOL`, out of the GPU share) take turns holding the other
  experts. The plan kernel of each decode step gives an expert in host memory the least recently used slot that
  the step does not use, and copies it from host memory in the same kernel (one block keeps PCIe busy). The
  expert products read every expert through pointer tables. All of it runs on the GPU, in the CUDA graphs.
- Prefill: before each layer's expert products, its experts in host memory are copied into one of two GPU banks
  on a copy stream, while the layer before computes (`PrefillStage`). A 100K-token prefill takes about as long as
  without offload.
- NUMA: each rank runs on the CPUs of its GPU's NUMA node, so that its pinned host memory is on that node. With 4
  V100s copying at once, each copy runs at 9.3 GB/s from local memory and at 4.7 to 6.4 GB/s from one node.
- `--expert-profile FILE` places the experts by FILE (when it exists and is for the same model) and adds the
  counts of the run to FILE when the engine stops (each GPU counts its experts' picks on the GPU). For example, a
  first run without offload learns the profile of a workload, and later runs use it:

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --expert-profile ~/fn-experts.json
  ```

  ```bash
  seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --expert-offload 0.25 --expert-profile ~/fn-experts.json
  ```

  Without a profile for the model, experts stay on the GPU by index, which misses about 8 times as often.

Decoding slows down when a step needs experts that are in host memory: each one crosses PCIe (2.8 MB per expert
and GPU for Flash-Next, 0.3 to 0.6 ms with 4 GPUs copying), and each layer waits for the GPU with the most misses.

The MXFP8 weights (attention, Gated DeltaNet and shared experts) are kept as FP8 with one scale per row
(`Checkpoint.mxfp8_rows`): each 32-value block moves by its scale's exponent below the row's largest, which rounds
0.01 to 0.02 % of the values (the smallest) to E4M3 subnormals and moves the weights by 3e-7 to 6e-7 relative.
`SEVENTY_MXFP8_ROWS=0` keeps them in FP16 instead (exact, twice the memory).

The engine measures, when it starts, the memory each GPU keeps for activations and CUDA graphs (Flash-Next on 4 GPUs
with MTP: about 2.8 GiB); `--activation-reserve` (GiB) sets it instead.

The experts in host memory are page-locked with `cudaHostRegister` on ordinary memory (`seventy/pinned.py`).
PyTorch's pinned allocator rounds each allocation up to a power of two (9 GiB locks 16 GiB), which would lock up to
twice the RAM that the experts take.

### 16 GB GPUs

Flash-Next (NVFP4) does not fit on 4 x 16 GB without offload: its weights take 19.2 GiB per GPU. With 60 % of the
experts in host memory it runs (measured on 4 x V100-SXM2-32GB with another process holding all but 16 GB of each
GPU; MTP, 8 streams, prefix cache, prefill budget 8192):

| Experts in host memory | GPU weights per GPU | Host memory | KV cache | One stream |
|---|---|---|---|---|
| 50 % | 11.6 GiB | 62 GiB | does not fit (0.4 GiB short) | |
| 60 % | 10.1 GiB | 69 GiB | 54,992 tokens | 44.5 tok/s |
| 70 % | 8.5 GiB | 75 GiB | 441,744 tokens | 33.8 tok/s (8 streams: 132 tok/s) |

The host memory column counts the n-gram tables (26.8 GiB) and the experts. With 2 x 32 GB + 2 x 16 GB the
16 GB GPUs set the KV cache, so the same settings apply. Fewer streams, no prefix cache or a smaller prefill
budget leave more memory for the KV cache.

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

## Not done

- Offloaded experts that a step needs are copied to the GPU. Running them on the CPU instead (KTransformers,
  llama.cpp, AdaOffload, Fiddler) reads them from host memory at CPU memory speed, and only the activations cross
  PCIe.
- Flash-Next's DFlash2 drafter; context past 524,288 tokens (1,000,000 with `--yarn-factor 4` needs more KV cache
  than 4 GPUs have without offload).
- GGUF: routed experts in host memory (`--expert-offload` reads NVFP4 experts only), the output head and the
  Gated DeltaNet output projection in their GGUF blocks (FP16 now), and the int8 dot product for the experts too:
  llama.cpp's product was slower than the FP32 grouped kernel for experts of Flash-Next size (rows of 640 and 2560
  values: 23 against 11 us for one token with the Q8_1 step, 104 against 37 us for the down projection of 4 tokens).
- Checkpoints in the compressed-tensors `mixed-precision` format (NVFP4 experts with FP8 attention).

Tried or measured, and not kept:

- Prefetch of offloaded experts (the next layer's router on this layer's input, as in Eliseev and Mazur, "Fast
  Inference of Mixture-of-Experts Language Models with Offloading"). The prediction finds 66 % of the next layer's
  experts in its top 10 (57 % two layers ahead). With MTP and `--expert-offload 0.25` on 4 GPUs, one stream made
  87 to 91 tok/s with the prefetch and 94 to 95 without: a copy takes about as long as a layer (0.3 ms), most
  predicted experts are not used, and the layer that needs a copy waits for it.
- Expert placement for prefill load balance (as DeepSeek's EPLB, without replicas). In a 100K-token prefill on 4
  GPUs, the GPUs wait 12 % of the time in the collectives; the wait after the MoE layer (a GPU with more routed
  tokens than the others) is 5 % of the prefill. A placement from an expert profile lowers the largest GPU share of
  a prefill's routed tokens from 1.21 to 1.16 times the mean (1.08 with 8 copies of the most used experts on each
  GPU, about 1 GB per GPU): about 1 % of the prefill. The share changes with each prompt.
