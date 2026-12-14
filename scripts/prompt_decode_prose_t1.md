## Primary Objective: Breakthrough Decode Speed for Non-Greedy Prose (`temperature=1.0`, `thinking=on`)

Your SOLE performance target is **decode tokens/sec** on 4× NVIDIA DGX Spark GB10 (TP=4, dual-HCA RoCE v2, 273 GB/s unified memory/rank) serving **`Ergo-1.1T-EXL3-2.5bpw-mul1`** (`K2=5` experts, `Q5 Hadamard KV` default, `PARALLEL=4`, `CONTEXT=524288`, `dspark=on`).
- **Prefill is already fast enough (~1,530–1,760 tok/s).** Do NOT spend time optimizing prefill — only ensure prefill does not regress or break.
- **Primary headline metric (optimize for THIS, not greedy):**
  - **Non-greedy prose decode tok/s with `temperature=1.0`, `top_p=0.99`, `thinking=on`** (chat completions with reasoning + prose answer), measured across:
    - `C=1` (short & medium prose, 512–1024 output tokens, averaged over >=3 diverse prose prompts / runs to control sampling variance)
    - `C=2` and `C=4` concurrent non-greedy prose (`T=1.0`, `thinking=on`)
    - Long-context non-greedy prose decode (`16K` and `64K` prompt + `T=1.0`, `thinking=on`)
  - Always report **accepted tokens/round**, **acceptance rate**, **draft/verify width distribution**, and **measured `w1..w9` / `sh2..sh36` costs** alongside wall tok/s.
  - Keep greedy (`T=0.0`) only as a determinism/correctness sanity check — never trade away `T=1.0` prose speed or sampling exactness.

## Be Open-Minded & Invent NEW Ways to Accelerate Decode

Do NOT limit yourself to incremental tweaks of existing kernels. Think from first principles about the entire decode critical path (`w1=45.05 ms`, `w4=68.30 ms`, `w8=86.75 ms`, `w9=89.78 ms`, `draft=6.00 ms`) and explore genuinely NEW ideas across all layers of the stack:

1. **Speculative Decoding / DSpark at `T=1.0` + `thinking=on` (huge upside):**
   - Why is acceptance lower at `T=1.0` prose than greedy/code, and how can we increase **expected accepted tokens per ms** *without* distorting the exact `T=1.0, top_p=0.99` target distribution?
   - Explore: **tree / multi-branch speculative verification** (e.g., top-2 branching on uncertain prose tokens where `w4..w9` marginal cost is only ~5–6 ms/row!), **entropy- / confidence-adaptive draft depth** (draft deeper during predictable thinking/boilerplate spans, stop early on high-entropy prose pivots), **exact rejection-sampling / residual-sampling kernel fusion** on GPU, **overlapping DSpark drafting with target verify / RoCE / host sampling**, **hybrid n-gram / suffix-cache + DSpark drafting** (especially for repeated entities/reasoning patterns in thinking traces), and **drafter calibration / tap / attention optimizations**.
2. **`K2=5` (`2.5 bpw mul1`) Specialized Decode Kernels:**
   - Current `0008-ergo-mul1-k5-25bpw-support.patch` reused `K2=6` (`24 words/tile`) schedules for `K2=5` (`20 words/tile`, `80 B`, `lane_words=2`). `K2=5` has smaller tiles, less SMEM, and different register pressure — re-tune warp/tile/split-K/stages specifically for `K2=5` across `w1` and `w2..w9`!
   - Explore **persistent / megakernel MoE decode**, **fusing router + input rotation + `up_proj` + ReLU^2 + `down_proj`**, **L2 cache residency / eviction policies** for shared/hot experts across `w2..w9`, and **expert-batching / dynamic width scheduling** tailored to GB10's 48 SMs.
3. **TP=4 RoCE v2 Communication & Overlap (128 all-reduces per decode step):**
   - Profile exact RoCE wait time vs compute in `w1..w9`. Explore **overlapping RoCE collectives with independent compute** (e.g. shared expert / attention / residual norm / router), **lower-precision or fused all-reduce payloads**, **zero-copy / GPU-initiated RDMA / reduced CPU poll jitter**, and **CUDA graph capture tightening** across `w1..w9`.
4. **Q5 Hadamard KV Decode Attention & Dense/Sampling Path:**
   - Optimize Q5 KV decode attention at `16K–128K` context (fused Q-Hadamard + Q5 dequant + FlashDecoding split-K, local 512-token ring fusion).
   - Optimize `w1..w9` dense Q8 projections (`QKV`, `O`, `shared_up/down`, `lm_head`) and eliminate any host-device syncs in `T=1.0` sampling + DSpark rejection verification.
5. **Cross-pollinate from SOTA:**
   - Inspect upstream ideas from FlashInfer, vLLM, SGLang, ExLlamaV3, Eagle-2/3 / Medusa / Sequoia tree-speculation, and Triton/CUTLASS Blackwell (`sm_121a`) kernels and adapt what fits GB10.

## Constraints & Verification
- Add new engine changes as clean numbered patches in `patches/engine-mul1/` (`0009-...`, etc.) on top of `0001..0008`; keep `patches/engine/` (`--mcg`) untouched and `./scripts/tests/run.sh` passing.
- Preserve **exact `T=1.0, top_p=0.99` target distribution** (no temperature hacking, no biased rejection sampling), full coherence (thinking + prose + `<ctrl2>` split + `<ctrl3>..<ctrl4>` tools), `Q5 KV` default, `PARALLEL=4`, and `CONTEXT=524288` within the 121 GiB/Spark memory ceiling (`avail >= 5.5 GiB` per Spark).
- Rebuild, deploy across `spark1..spark4`, and verify live on `http://10.80.0.1:8888/v1` (always use `NFS_MOUNT_OPTS="ro,nfsvers=4.1,nosharecache,rsize=1048576,wsize=1048576,nconnect=4,hard,timeo=600,retrans=2"` and `READY_TIMEOUT=1500`).
- Only keep changes that produce a **verified, statistically clear win** on `T=1.0, thinking=on` prose decode; revert anything neutral or regressive and document why.
