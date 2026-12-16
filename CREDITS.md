# Credits

This repository is a recipe: scripts, a Dockerfile, and a patch series that run **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook) across two NVIDIA DGX Sparks (GB10, TP=2). Its own work is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the accompanying notices.

## Model and Weights

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash, its DSpark draft blocks, its reference inference code, and its unquantized Engram n-gram tables (shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1017`, MIT).
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**: the `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` EXL3 1.7.1 (`mul1`, 2.92 bpw) quantization served by this recipe (MIT).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 quantization format (`mul1` codebook), and its quantizer (MIT).

## Engine and Kernels

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([ashhart](https://github.com/ashhart))** and the TensorFold contributors (Apache-2.0): the native Zig (`0.17.0`) `dsv41-serve` engine, CUDA kernels, dual-rail RoCEv2 transport, and OpenAI-compatible server (`83b5b7f1`).
- **[spark-attic](https://github.com/bertholomus/spark-attic)** by **bertholomus** (MIT OR Apache-2.0): GB10 display-carveout lending daemon (`atticd`) used optionally to place KV pool tensors in unused display memory on headless DGX Sparks.
- **[jayleaton](https://github.com/jayleaton)**: DeepSeek-V4.1 EXL3 integration and reference Triton AOT / RoPE asset tooling ([`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: the GB10 / 2× DGX Spark TP2 CUDA & Zig optimization patch series (`zig/patches-upstream/0001`–`0069`) — including FP8 `QMMA.16832` `mul1` prefill, full-vocab graphed Markov-Gumbel DSpark drafting, `W=3→J=2` draft compaction, `KV_SPLIT=0` replicated compressed MLA KV, Engram WKV sharding & NVMe APST keepalive, deferred ALL4 mHC, and compact target nucleus sampling.

## Recipe Scripts and Validation Tools

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: `start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/generate_assets.sh`, `scripts/memguard.sh`, and `tools/exact.py` (adapted from [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold) and [DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)).
- **webzone**: dual PCIe ConnectX-7 twin-rail RoCE detection in `scripts/nodes.sh`.
- **[Alexbob0](https://github.com/Alexbob0)**: SSH hostname worker support and `tools/end_of_turn.py`.
- **john**: per-rank rendezvous addressing.
- **[SvangenStudios](https://github.com/SvangenStudios)**: `stop.sh` exit status handling and `tools/validate.py` checks.
- **[yume-arasaki](https://github.com/yume-arasaki)**: `tools/bench.py` port default resolution.
- **Eduardo Florencio ([eduffd](https://github.com/eduffd))**: `tools/anthropiccheck.py`.

## Hardware and Base Container

- **[NVIDIA](https://www.nvidia.com)**: DGX Spark / GB10 hardware and the `nvcr.io/nvidia/pytorch:26.07-py3` base container (CUDA, NCCL, cuBLAS; under NVIDIA's container license).
