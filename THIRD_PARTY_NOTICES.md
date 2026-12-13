# Third-Party Notices & Credits

This project is a specialized Apple Silicon (Metal 4) fork of **[Strata](https://github.com/Niko1221/Strata)**, distributed under the MIT License (see [LICENSE](LICENSE)).

## Core Codebase & Libraries

- **Strata** (`https://github.com/Niko1221/Strata`)
  - Copyright (c) 2026 Niko1221 and the Strata contributors
  - License: MIT License
  - Base engine, GDN/QSA/MoE Metal foundations, conversation cache/spill infrastructure, OpenAI/Anthropic HTTP server.
- **ggml / llama.cpp quant layouts** (`third_party/ggml`, `third_party/strata-ggml`)
  - Copyright (c) The ggml authors
  - License: MIT License
- **Apple `metal-cpp`** (`https://developer.apple.com/metal/cpp/`)
  - Downloaded at build time (pinned SHA-256); subject to Apple's Apache-2.0 / Apple Metal C++ license terms.

## Model Weights, Quantizations, Adapters & Research Credits

Model files are downloaded separately at setup time and retain their respective licenses:

- **Qwen4-35B-A3B** — Alibaba Qwen Team (Apache-2.0 / Qwen License)
- **GSQ-RCO Quantizations** — [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Looped-Qwen4-35B-A3B (`v2.2` Open-Channel Pure-Recurrence adapter)** — [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
- **DFlash 2 Speculative Drafter** — [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **PLE-Q4 Per-Layer Embedding Table** — [Strata Engine](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)
- **GSQ-RCO Bundle & Opt-in `cvec-nht` Control Vector** — [alesha-pro](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
- **UD-IQ4_XS Quantization** — [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **GDN Checkpoint Compression Inspiration** — [incoai/splash](https://github.com/incoai/splash) (adapted and extended here to IEEE FP16 with automatic FP32 fallback and bidirectional spill compatibility)
- **Metal 4 MMA & Sprint Optimizations** — [RiccardoTOTI/strata-metal](https://github.com/RiccardoTOTI/strata-metal) (MIT License; HC/Dense `simdgroup_matrix` MMA kernels, fused `shexp_gu_swiglu_q8_f16`, `MOE_H16_ONLY`/`MOE_NE8`/`XPREP_MASK`, flat command encoder, `Zero-Cut` pinned-resident layers, `MFlashKV` hot-identity zero-cut, and `MTLBinaryArchive` disk pipeline cache — ported and integrated with M4 Pro crossover tuning, Looped v4/ACE/RLD, `router_bf16`, and `MFlashKV` zero-copy swap pool)
- **Upstream `Niko1221/Strata` Community PR Backports** — Split Metal QSA top-k & 1-read `qsa_score_t` (`ain-soph`, PR `#9670`, adapted for `STRATA_IDX_F16`, streaming `PromptGemm`, and M4 Pro `T=1..8` crossovers), bounded Metal prompt watchdog allowance (`XindaLi304`, PR `#9663`), SSD-writer RAM settling before park refusal (PR `#9668`), and transactional `ConversationCache::put()` preservation (PR `#9703`)
