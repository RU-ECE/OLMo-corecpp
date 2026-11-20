# Speed results ledger (branch `speed/phase0`)

Every measurement behind the speed plan, with how it was taken, so a paper can be written from this file.
Plan doc: https://claude.ai/artifact/XVZFJqNuN5APh8hLGwi1t6 . Raw logs: `runs/killtest/`, `runs/colab/`.

Hardware: **M4 Pro** = Apple M4 Pro, 16-core GPU, 24 GB, LibTorch 2.14 (Homebrew), MPS, fp32.
**A100** = Colab Pro, A100-SXM4-40GB (sm_80), torch 2.14.1+cu130, CUDA 13.0.
All timings are medians of repeated runs after warm-up.

## 1. Correctness fixes (each test fails on the old code, passes now)

| Bug | Fix | Proof (old → new) | Test |
|---|---|---|---|
| 1 cuBLASLt `fast_linear` outside autograd | fast path only when autograd is not recording | A100: 12/30 params got a gradient → 30/30 | `test_grad_coverage cuda` |
| 2 DDP hooks | post-accumulate hooks reduce `.grad`; sync only the last micro-batch; double reduce is an error | 2 ranks, 3 steps: old ranks 0.22 apart even at accumulation 1; new = reference to 1e-16 | `test_ddp_accum` |
| 3 zwt `fire_idx` never reset | per-step counter, unreduced step refused | old counter fails at step 2 | `zwt_ddp_loopback_tests` |
| 4 SIMD CPU kernels cut the graph | autograd path when an input or weight needs a gradient | CPU: 2/30 → 30/30 params trained | `test_grad_coverage cpu` |
| 5 speculative decoding | suffix-causal mask for cached multi-token blocks; exact linear, draft-model and tree steps | 46 checks speculative == greedy; old mask fails 16; context-blind tree accepts 0–4 of 26–30 | `test_spec_greedy` |
| latent | `embed_scale` applied twice; uint16 tokens read as int16; sliding-window decode ignored the window | — | `test_spec_greedy` (window) |
| found while testing | packed-QKV and RoPE caches ignored device moves/reloads; MPS `.to(kCPU, kFloat64)` returned garbage logits; LibTorch 2.14 needs C++20 (autocast probes silently fell back) | real OLMo-2 1B: greedy on MPS printed "iesziesz…" → correct text | `test_spec_greedy mps`, `bench_spec_decode` |
| 6 DoRA finetunes did not start from the base model | `init_weights()` (run by `main.cpp` for every job, finetunes included) drew every 2-D block parameter from N(0, 0.02), DoRA's `lora_B` too, so W + s·BA ≠ W before step 0; adapters now keep their own init (also in µP init) | tiny model: step-0 logits 11% off the base → 1.6e-7; max \|lora_B\| 0.06 → 0 | `test_dora_init` |
| 8 RoPE did nothing on CUDA | all four `kernels/rope.cu` kernels read the cos/sin tables at `[col]`, i.e. position 0 (cos 1, sin 0) for every token, while attention passes one row per position; the backward (ATen) did rotate, so forward and backward disagreed. Kernels now index `(row mod S)·D + col`, with a reference fallback for any other layout | kernel vs reference max \|diff\|: fp32 7.28 → 0, bf16 7.81 → bf16 rounding (equal to rotating everything as position 0). OLMo-2-1124-7B main loss on 4 REDACTED windows, bf16: CUDA backend 6.559, without it 1.034, Hugging Face 1.039 | `test_cuda_parity` (new RoPE case), `eval_sft_loss --cuda-backend 1`, `scripts/hf_sft_loss.py` |
| 7 checkpoint save held the model in RAM 4–6× | archives serialised into an ostringstream, copied to a string, then to a byte vector (load: the same); `save_async` also cloned on the GPU first. Local checkpoints now stream to/from the file; snapshot copies straight to host | 7B DoRA save on Colab peaked at 69.6 GB host RSS and was OOM-killed. 512 MB model: +3,009 MB (5.9×) → +449 MB (0.9×) | `test_checkpoint_io` (`OLMO_CKPT_BYTES=1` plants the old path) |

## 2. SL-MTP (shared-logit low-rank MTP heads)

Math: head k is `u_k = a_k h + U_k V_kᵀ h` through the shared final norm and LM head; factored as
`logits_k = (a_k y + T_k c_k) · rsqrt(mean(u_k²)+eps)`, `y = W(g⊙h)` shared, `T_k = W diag(g) U_k`.
Exactness: factored vs direct, all gradients, fp64: ≤ 3e-15 (`test_slmtp`); a planted missing rms(u) gradient is caught (rel err 13).

**Kill test** (frozen OLMo-2-0425-1B, TinyStories, 507k tokens, 1 epoch, best of 3 learning rates per variant;
56k held-out positions). Top-1 at t+2 / t+3 / t+4:

| Heads (3) | Params | Top-1 | Agrees with model's greedy pick | a |
|---|---|---|---|---|
| Full rank (lr 1e-3 of {3e-4, 1e-3, 3e-3}) | 12.6M | 34.2 / 21.2 / 15.6 | 36.7 / 22.1 / 16.2 | — |
| SL-MTP r=512 | 6.3M | 32.6 / 19.8 / 14.5 | 35.7 / 20.8 / 15.0 | 1.00 |
| SL-MTP r=128 | 1.6M | 30.7 / 18.4 / 13.9 | 33.8 / 19.5 / 14.6 | 0.94 |
| SL-MTP r=32 | 0.4M | 27.0 / 15.3 / 11.4 | 30.1 / 16.5 / 12.3 | 0.93 |
| r=128, a pinned 0 | 1.6M | 26.6 / 16.2 / 12.7 | 28.4 / 17.0 / 13.3 | 0 |

**Training cost**, vocabulary side, forward + backward, 3 heads, rank 64 (`bench_slmtp`):

| Hardware | Precision | Shape (d, V, tokens) | Full heads, repo's fused CE | SL-MTP chunked | Change |
|---|---|---|---|---|---|
| M4 Pro | fp32 | 2048, 50304, 1024 | 980 ms | 406 ms | −59% |
| M4 Pro | fp32 | 4096, 100352, 512 | 4,110 ms | 834 ms | −80% |
| A100 | fp32 | 2048, 50304, 2048 | 389 ms | 107 ms | −72% |
| A100 | fp32 | 4096, 100352, 1024 | 1,081 ms | 205 ms | −81% |
| A100 | bf16 | 2048, 50304, 2048 | 96.5 ms | **24.7 ms** (row kernels + mixed-dtype dW) / 73.9 ms (LibTorch) | −74% |
| A100 | bf16 | 4096, 100352, 1024 | 337.6 ms | **35.5 ms** / 110.8 ms | −89% |

Against full heads that keep every logit in memory (fastest possible full-head form, memory grows with
tokens × vocab): bf16 1B 28.4 → 24.7 ms (−13%), 7B 52.6 → 35.5 ms (−32%). The first kernel version (before
mixed-dtype dW accumulation and the one-pass T build) took 37.9 / 77.0 ms. Rank 512 gives no speed gain.
CUDA row kernels match the reference path to 3.2e-7 (fp32), 7e-3 (bf16).

**Decoding** (OLMo-2 1B fp32 on the M4 Pro GPU, rank-128 heads from the kill test, 6 prompts × 128 tokens,
output identical to plain greedy in every run):

| Mode | Tokens per step | Speed vs plain greedy |
|---|---|---|
| linear, 1 draft | 1.29 | 1.08× |
| linear, 2–3 drafts | 1.31–1.32 | 0.98–0.99× |
| tree, fanout 2–3, depth 1–3 | 1.44–1.66 | 0.51–0.61× (two forwards per step today) |

Draft step cost (3 heads): 3.8 → 0.73 ms (1B, 5.2×) and 7.2 → 0.69 ms (7B, 10.5×) on the M4 Pro.

**Training the heads for drafting (2026-11-15).** Acceptance is what limits the speedup, so the heads
were trained longer, on more text, and against the model's own greedy picks instead of the real next
token (`slmtp_killtest train --target greedy`: head k learns the token the model itself would choose at
t+k+2, which is exactly what a greedy verify accepts; the pick is cached by `extract`). Same frozen
OLMo-2-0425-1B, rank 128, decoding 6 prompts × 128 tokens from stories past index 20,000 (never
trained on), output identical to plain greedy in every run:

| Heads | 1 draft | 2 drafts | Acceptance (1 draft) | Tokens per forward (2 drafts) |
|---|---|---|---|---|
| 1 epoch, 0.45M tokens, real next token (kill test) | 1.168× | 1.083× | 37.7% | 1.42 |
| 4 epochs, same tokens, real next token | 1.180× | 1.161× | 39.7% | 1.53 |
| 4 epochs, same tokens, model's own picks | 1.202× | 1.209× | 43.0% | 1.60 |
| 2 epochs, 1.6M tokens, model's own picks | **1.241×** | **1.261×** | **47.9%** | 1.66 |

On the earlier prompt set (stories past 2,000) the same progression is 1.065× → 1.152× → 1.177× (1 draft).
Training against the model's whole distribution instead of its pick (`--target soft`, from the cached h,
same data and epochs) is a tie: 1.214× / 1.204×, acceptance 44.5% vs 43.0%. More text is the lever that works.
Each step helps: longer training, self-distillation (+4 points of agreement over the real-token target
at equal training) and more text. The plan's ~1.9× needs about 70% acceptance; the next levers are more
text and training the heads with the trunk (FastMTP's route to 2×).

## 3. Factored DoRA (published: arXiv 2603.22276; adopted, not claimed)

`y = (m/‖W+sBA‖)·(xWᵀ + s(xAᵀ)Bᵀ)`, with the row norm from `‖W_i‖² + 2s·B_i·(WAᵀ)_i + s²·B_i(AAᵀ)B_iᵀ`.
No weight-sized tensor is built or kept for the backward, and the frozen base needs no dW′ GEMM.
Equals the materialised form to fp32 precision (both compute the norm in fp32 by design); a planted missing
cross term is caught (`test_dora_factored`).

| Hardware | Shape (tokens, in → out, rank) | Materialised | Factored | Speedup |
|---|---|---|---|---|
| M4 Pro fp32 | 2048, 4096 → 11008, 32 | 143.9 ms | 102.6 ms | 1.40× |
| A100 fp32 | 2048, 4096 → 11008, 32 | 42.5 ms | 22.3 ms | 1.90× |
| A100 bf16 | 2048, 4096 → 11008, 32 | 5.3 ms | 2.9 ms | 1.84× |
| A100 fp32 | 4096, 4096 → 4096, 32 | 23.6 ms | 16.5 ms | 1.43× |
| A100 bf16 | 4096, 4096 → 4096, 32 | 2.9 ms | 2.3 ms | 1.24× |

## 4. Structural tokenizer (repo's "novel tokenizer")

Lossy: 0/103 files round-trip (`test_structural_roundtrip`). It drops indentation, slot whitespace and
boundaries, and all GPT-2 ids ≥ 50,000. Its 9.6% fewer tokens on code cannot be claimed until it is lossless.

## 5. REDACTED demo on the A100 (7B DoRA SFT, `scripts/colab_REDACTED_demo.sh`)

**Data** (12 gate-passing REDACTED agent trajectories, ×4 upsampled, + Tulu-3 general conversations at 3:1).
Trajectories are 3k–12k tokens. Sequence length is 4096: OLMo-2-1124-7B's trained context and the cap
REDACTED's qrt runtime applies (`n_ctx ≤ n_ctx_train`).

| Sequence length | REDACTED conversations kept (of 48) | Tokens |
|---|---|---|
| 2048 (first attempt) | 0, so the demo would have learned nothing from REDACTED | 52,765 |
| 4096 | 28 (7 unique) | 145,005 |
| 6144 / 8192 | 44 (11 unique) | 220,917 |
| 12288 | 48 | 260,761 |

Packing fix: llm-cpp trains on fixed windows `tokens[k·S : k·S+S]`. Concatenated conversations cut one at
**34 of 34** window boundaries, so the second half of most trajectories trained without its system
prompt and task, and 1,203 assistant tokens after the last window were never trained. Whole-conversation
bin packing (`prep_REDACTED_sft.py --layout windows`, REDACTED repo): 0 cuts, 0 lost, 1.7% padding, 36 windows,
85,133 trained tokens (`check_sft_windows.py`, which fails on the old layout).

**Ablation** (OLMo-2-1124-7B, DoRA r=32 on all 7 projections, pure bf16, full activation checkpointing,
4 × 4096 tokens per step, same data order; 8 steps each, steady-state = median of steps 2–7):

| Configuration | Step | Tokens/s | Speedup | Logged loss after 7 steps |
|---|---|---|---|---|
| Materialised DoRA + 2 full-rank MTP heads (the repo's recipe) | 7,866 ms | 2,083 | 1.00× | 2.376 |
| Factored DoRA + 2 full-rank heads | 6,402 ms | 2,559 | **1.23×** | 2.375 |
| Factored DoRA + 3 SL-MTP heads (r=128, chunked loss, row kernels) | 6,142 ms | 2,668 | **1.28×** | 2.541 (3 heads, not comparable) |

Re-run with all fixes (2026-11-15 00:54); the pre-fix run's step times agree within 0.3%. The SL-MTP run trains
one more head and is still the fastest. Logged loss = main CE + 0.1 × mean head CE, so it is not comparable
across head types. Estimated utilisation ≈ 38% of A100 bf16 peak (FLOP count: ≈ 45 GFLOP per token with
full recompute and a frozen base). nvidia-smi peaks (31–40 GB) track the caching allocator, not need, and
changed between identical runs, so no memory claim is made.

**Correctness check:** after the RoPE and DoRA-init fixes, the trainer's own main loss (no MTP heads, lr 0,
one epoch of the 36 windows) is **0.9648** against Hugging Face's **0.9657** (before: 6.5314).

**Demo model v0** (base OLMo-2-1124-7B, ChatML, 27 steps = 3 epochs, LM head frozen, Q4_K_M 4.47 GB exported).
Hugging Face on the same windows: main loss 0.966 → **0.839** (mean per window); `<|im_end|>` 24.6 → 11.5 nats.
Greedy reply to a REDACTED task: the base model repeats the prompt; the demo emits a correct `REDACTED_scaffold`
tool call (name, category, widget, prefix) but never ends its turn, because a base model has never produced
`<|im_end|>` and low-rank adapters barely move that output row.

| Start (same 7 REDACTED conversations, 27 steps; Hugging Face scores) | Main loss, mean per window | Turn-end token (nats) | Greedy reply stops |
|---|---|---|---|
| Base, untrained (ChatML) | 0.966 | 24.6 | no (repeats the prompt) |
| Base, DoRA, LM head frozen | 0.839 | 11.5 | no: correct tool call, then loops |
| Base, DoRA + LM head trained (`train_lm_head`, +2% step time) | 0.616 | 5.96 | no: complete tool call, then loops |
| OLMo-2-1124-7B-**Instruct**, untrained (its own Tulu format) | 0.682 | 1.93 | n/a (writes code instead of a tool call) |
| **Instruct, DoRA, 27 steps** | **0.486** | **0.28** | **yes**, after 102 tokens: a `REDACTED_scaffold` call, then `<\|endoftext\|>` |

The trained Instruct reply has the right tool and widget id/category but drops `class_name` and `prefix` and
adds junk keys: format and stopping are solved, argument correctness needs more than 7 conversations.

Untrained Instruct is already near the trained base model and knows its turn end, so it is the starting point
for the real demo (`BASE_MODEL=allenai/OLMo-2-1124-7B-Instruct`). Export (merge 14.5 min, HF write ~13 min,
GGUF + Q4_K_M ~10 min) now takes longer than training; writing the merge in bf16 would halve the first two.

**More data, then the real test (2026-11-15).** 46 new tasks (38 train, 8 held out, `make_tasks.py`).
Qwen2.5-Coder-32B-Instruct as the agent on the 38 × 3 runs: 99 of 138 trajectories (with the original 24)
pass all three REDACTED gates (79% of the new runs). OLMo-2-7B-Instruct + DoRA on them (140 REDACTED + 198 general
conversations, 471k tokens, 87 steps at 6,168 ms): main loss on its training windows 0.321, turn end 0.107.

Scored by REDACTED's own gates on the 8 held-out tasks (×2 attempts, temperature 0.2, 30 steps, qrt Q4_K_M,
4096 context):

| Model | All 3 gates | Contract | Render | Acceptance | 6-task benchmark |
|---|---|---|---|---|---|
| OLMo-2-7B-Instruct, untrained | 0/16 | 0 | 0 | 0 | 0/6 |
| + DoRA on 99 REDACTED trajectories | 0/16 | 7 | 5 | 0 | 0/6 |

A first scoring gave 0/16 for both for a different reason: OLMo-2-Instruct's chat template drops tool
results and call arguments, so the served model never saw what its tools returned and repeated its first
call. `REDACTED_tulu_tools.jinja` (REDACTED repo) renders them exactly as training did (identical text on all 24
trajectories) and is now stamped into the exported GGUF. With it the trained model works through real agent
steps (scaffold, write files, `REDACTED_check`, fix), and no run hit the context limit; it fails on code: most
widgets do not parse (unexpected end of input, invalid regular expression) or lack the requested controls.
OLMo-2-7B is a general model; the next lever is a code base model (scores below).

**Limit of the first data:** 6 tasks, 12 passing runs, 7 that fit 4096 tokens. A usable agent needs more: 46 new
tasks (`bench/REDACTED/make_tasks.py`, 38 for training, 8 held out), trajectories generated with
Qwen2.5-Coder-32B-Instruct and kept only when all three REDACTED gates pass, then scoring on the held-out tasks
with the same gates.

### 5b. Qwen2 (Qwen2.5-Coder) in llm-cpp

Reference scores on the same held-out tasks put the code models far ahead of the trained OLMo-2-7B
(Qwen2.5-Coder 7B 1/16, 14B 6/16, 32B 10/16), so the demo moves to Qwen2.5-Coder-14B-Instruct.
New in llm-cpp: `block_type pre_norm`, q/k/v bias (`attention_bias`), an exact FFN width
(`ffn_hidden_size`), the Qwen2 name map in `convert_hf` (pre-norm: `input_layernorm` is the attention
norm, `post_attention_layernorm` the FFN norm; tied embeddings copied), and `configs/qwen2.5_coder_14B.json`.

Logits against Hugging Face (`tools/test_hf_logits`, `scripts/hf_logits.py`; full forward, prefill then
KV-cached decode, and the DoRA model in train mode at step 0):

| Model | fp32, max rel diff | greedy agreement |
|---|---|---|
| tiny random Qwen2 (GQA 8/2, FFN 344, random biases and norms) | 4.7e-7 | 96/96 |
| Qwen2.5-Coder-0.5B-Instruct | 1.5e-5 | 128/128 |

In pure bf16 the 0.5B model is 5.3e-2 from the fp32 reference, inside Hugging Face's own bf16 error
(7.7e-2, same 124/128 greedy agreement). Planted faults fail the test: wrong block type or a missing bias
(the converter now refuses: every checkpoint tensor must land, every parameter must be filled), and a wrong
rope theta (rel 1.3e-2 while greedy still agrees, which is why the gate is the tolerance, not argmax).

Memory, so a 14B fits one GPU and an 83 GB host: the model is built in bf16 from the start (`bf16=1`),
and `finetune_from`, the parity tools and the merge stream the checkpoint into the existing parameters
(`load_matching`: copy by name, dtype and device follow the model; unexpected or missing tensors are
errors). Before, the base load built a second full model in fp32: 2 × 59 GB for 14B.

Training data for an instruct model must be the tokens its server runs. The serving runtime (llama.cpp's
Jinja engine) tokenizes message text and template text separately, so no token crosses a boundary such as
`History.` | `\n\n# Tools`; tokenizing the rendered string whole matched 0 of 12 real agent prompts. The
data is now produced by the serving code itself (12/12 identical, 0.5B and 14B GGUFs), and each turn is
trained on the compacted context the agent actually sends at that step.

**The 14B demo (A100 80GB, 2026-11-15).** DoRA r32 on every projection of Qwen2.5-Coder-14B-Instruct,
LM head frozen, 2 epochs over 99 gate-passing teacher runs (712 per-step samples) + 356 general chat
samples: 410 windows of 6144 tokens, 2.52M tokens (303k trained), 205 steps of 4 × 6144 tokens at
14.74 s = 1,670 tok/s, 56 min, peak 60.5 GB. Starting loss checked against Hugging Face first (1.1381 vs
1.1333 on 6 windows). Merge, Qwen2 HF export, GGUF, Q4_K_M; the served prompts tokenize identically
with the trained and the base GGUF.

Held-out (8 unseen tasks, every attempt must pass contract, render and hidden acceptance; temperature
0.2, 30 steps, qrt Q4_K_M):

| | first gates | gates with explained syntax errors + privacy rules |
|---|---|---|
| Qwen2.5-Coder-14B-Instruct, untrained | 16/48 (33%) | 8/32 (25%) |
| **+ DoRA on REDACTED trajectories** | **19/48 (40%)** | **19/32 (59%)** |
| Qwen2.5-Coder-32B-Instruct (the teacher) | 10/16 | |
| Claude Code (Opus 5.5), 1 attempt | 7/8 | |

The failed trained runs were one loop: "syntax error at line N" with no code led the model to comment
out line N, then N+1 (each comment breaks a chained statement: "Unexpected token '.'"). With the error
shown with its code and a repair hint, the trained model fixes it; the untrained one does not use the
hint (25%), so under the product's gates the finetune more than doubles the pass rate
(two-proportion z ≈ 2.7).

Bug found by the 14B run: the CUDA RMSNorm backward refused rows wider than 4096 ("D must be in
(0, 4096]", the first backward of Qwen2.5-14B's d = 5120). The cap was a shared-memory guess: two fp32
rows fit the default 48 KB up to D = 6140, wider rows now opt in to the device's larger shared memory,
and rows that still do not fit use the exact formula in ATen. `test_cuda_parity` checks the gradient at
D = 768, 5120, 8192 (opt-in) and 24576 (fallback), bf16 and fp32: all pass on the A100.

Closed 2026-11-20 (Colab A100-40GB): the two fused-kernel "failures" of 2026-11-15 (fused FFN WMMA bf16 forward
off by 128, fused QKV+RoPE bf16 q/k off by 0.5) were the test's fixed absolute tolerances, not the kernels.
Unscaled randn inputs put the FFN output at 2.3e4 (one bf16 step = 128) and q/k at ~150. Against an fp64 truth
the fused kernels' relative error equals plain ATen bf16's (FFN 3.464e-3 vs 3.464e-3; q 4.00e-3 vs 3.97e-3;
k 2.97e-3 vs 3.86e-3), and on inputs scaled to O(1) outputs they pass the original absolute tolerances with
room (FFN 0.016 vs 0.2; q 0.031, k 0.016 vs 0.05). Planted 2% errors fail the new check. The same work found
the RMSNorm bf16 grad_w tolerance (0.15) below one bf16 step at d = 24576; it is now one step of the value's
magnitude, with a planted 5% error shown to fail. Full output: `docs/results/colab-2026-11-20/cuda_parity_a100.md`.

## 5b. Colab run of 2026-11-20 (all compute on Colab)

Results and raw-number tables in `docs/results/colab-2026-11-20/`: SL-MTP heads on 16M tokens (1.178x at
30 prompts, 48.3% draft acceptance; head capacity ruled out as the limit), CUDA parity (fused-kernel items
closed), the colibri CPU baseline, and the first gaze-model check against UEyes.

## 6. Ideas and open problems (not yet measured)

- Fuse the logit GEMM into the SL-MTP row kernel (bf16 already beats materialised full heads; fusion would cut the remaining [tokens × vocab] passes).
- Tree speculation: write the accepted nodes' KV during the verify, removing the second forward per step.
- Train SL-MTP heads with the trunk and on more text (acceptance 48% with self-distilled heads on 1.6M tokens, 1.26×; ~70% would give ~1.9× decode).
- Make the structural tokenizer lossless (slot boundaries, whitespace, full BPE range), then measure.
- Re-run the 2× H100 DDP baselines (old code never synchronised ranks).
- Metal: the measured missing "free verify window" in llama.cpp (51 → 219 ms for 2 → 7 tokens on 7B q4).
