<div align="center">

# AscendGym Optimized Operators

### *AscendC Kernel Implementations & Agent Trajectories*

Powered by **`Seshat-kernel-suite-v1`** on **[AscendGYM](https://slai-aitp-admin.github.io/AscendGYM/#/)**

[![Benchmark](https://img.shields.io/badge/Benchmark-AscendGYM-0ea5e9?style=for-the-badge)](https://slai-aitp-admin.github.io/AscendGYM/#/)
[![Agent](https://img.shields.io/badge/Agent-Seshat--kernel--suite--v1-6366f1?style=for-the-badge)](.)
[![Operators](https://img.shields.io/badge/Operators-17-10b981?style=for-the-badge)](#benchmark-summary)
[![Peak Speedup](https://img.shields.io/badge/Peak%20Speedup-3.3742x-f59e0b?style=for-the-badge)](#benchmark-summary)
[![Mean Speedup](https://img.shields.io/badge/Mean%20Speedup-1.88x-3b82f6?style=for-the-badge)](#benchmark-summary)
[![Platform](https://img.shields.io/badge/Target-Ascend%20NPU%20(AscendC)-ef4444?style=for-the-badge)](#what-are-ascend-operators)

<br />

[What Are Ascend Operators?](#what-are-ascend-operators) •
[Benchmark Summary](#benchmark-summary) •
[Repository Structure](#repository-structure) •
[AscendGYM](https://slai-aitp-admin.github.io/AscendGYM/#/) •
[CUDA Kernel](#cuda-kernel-coming-soon)

</div>

---

## Highlights

| Optimized Operators | Peak Speedup | Mean Speedup | Candidate Versions Evaluated |
| :---: | :---: | :---: | :---: |
| **17** | **3.3742x** (`fused_gdn_gating`) | **1.88x** | **180** |

---

## What Are Ascend Operators?

> **什么是 Ascend 算子？**

**Ascend Operators (Ascend 算子)** are the core compute kernels executed on **Huawei Ascend AI Processors (NPUs)** under the **CANN (Compute Architecture for Neural Networks)** software stack. Much like CUDA kernels on NVIDIA GPUs, Ascend operators—written in **AscendC**—execute tensor primitives directly on the NPU's **AI Core** (Vector, Cube, and Scalar units).

In modern LLM and Mixture-of-Experts (MoE) architectures, memory-bandwidth-bound and fusion-sensitive operators—such as `RMSNorm`, `SwiGLU`, `RoPE`, `SparseFlashAttention`, `MLAProlog`, and `MoETokenUnpermute`—dominate end-to-end inference and training latency. By co-optimizing **host tiling** and **device AscendC pipelines**, `Seshat-kernel-suite-v1` achieves **1.40x – 3.37x** speedups over baseline kernels while passing strict golden-compare numerical checks.

---

## Benchmark Summary

> All 17 operators verified against frozen golden-compare tests on Ascend NPU (`8` total runs, `3` warmup runs, `mean` statistic).

| # | Operator | Speedup | Visual | Best | Backups | Run Tag | Source |
| :-: | :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `fused_gdn_gating` | **3.3742x** | `████████████████████` | `v8` | 15 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](fused_gdn_gating_S3.3742x/) |
| 2 | `clipped_swiglu` | **2.6381x** | `████████████████░░░░` | `v6` | 13 | `SESHAT-KERNEL-SUITE-V1-RUN-20261129-211825` | [Open](clipped_swiglu_S2.6381x/) |
| 3 | `interleave_rope` | **2.3492x** | `██████████████░░░░░░` | `v7` | 12 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](interleave_rope_S2.3492x/) |
| 4 | `hc_pre_sinkhorn` | **2.1169x** | `█████████████░░░░░░░` | `v3` | 8 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](hc_pre_sinkhorn_S2.1169x/) |
| 5 | `swi_glu` | **2.0660x** | `████████████░░░░░░░░` | `v3` | 10 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](swi_glu_S2.0660x/) |
| 6 | `moe_token_unpermute` | **2.0419x** | `████████████░░░░░░░░` | `v4` | 11 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](moe_token_unpermute_S2.0419x/) |
| 7 | `hc_post` | **1.8612x** | `███████████░░░░░░░░░` | `v2` | 10 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](hc_post_S1.8612x/) |
| 8 | `moe_gating_top_k` | **1.7570x** | `██████████░░░░░░░░░░` | `v2` | 8 | `SESHAT-KERNEL-SUITE-V1-RUN-20261202-235800` | [Open](moe_gating_top_k_S1.7570x/) |
| 9 | `mla_prolog` | **1.6708x** | `██████████░░░░░░░░░░` | `v5` | 11 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](mla_prolog_S1.6708x/) |
| 10 | `recurrent_gated_delta_rule` | **1.6545x** | `██████████░░░░░░░░░░` | `v2` | 7 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](recurrent_gated_delta_rule_S1.6545x/) |
| 11 | `add_rms_norm` | **1.6070x** | `██████████░░░░░░░░░░` | `v3` | 8 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](add_rms_norm_S1.6070x/) |
| 12 | `rms_norm` | **1.5760x** | `█████████░░░░░░░░░░░` | `v5` | 11 | `SESHAT-KERNEL-SUITE-V1-RUN-20261129-211825` | [Open](rms_norm_S1.5760x/) |
| 13 | `moe_fused_topk` | **1.5754x** | `█████████░░░░░░░░░░░` | `v4` | 13 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](moe_fused_topk_S1.5754x/) |
| 14 | `rope_with_sin_cos_cache` | **1.4551x** | `█████████░░░░░░░░░░░` | `v3` | 8 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](rope_with_sin_cos_cache_S1.4551x/) |
| 15 | `sparse_flash_attention` | **1.4093x** | `████████░░░░░░░░░░░░` | `v8` | 13 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](sparse_flash_attention_S1.4093x/) |
| 16 | `qkv_rms_norm_rope_cache` | **1.4039x** | `████████░░░░░░░░░░░░` | `v4` | 11 | `SESHAT-KERNEL-SUITE-V1-RUN-20261201-202746` | [Open](qkv_rms_norm_rope_cache_S1.4039x/) |
| 17 | `lightning_indexer` | **1.4022x** | `████████░░░░░░░░░░░░` | `v5` | 11 | `SESHAT-KERNEL-SUITE-V1-RUN-20261130-015206` | [Open](lightning_indexer_S1.4022x/) |

---

## Repository Structure

```text
.
├── MANIFEST.json                     # Machine-readable summary of all 17 operators
├── README.md                         # Project overview & benchmark table
├── README.txt                        # Package manifest note
└── {op}_S{speedup}x/                 # One directory per optimized operator
    ├── META.json                     # Operator-level run metadata & best version info
    ├── client/                       # Full agent optimization trace & evaluation logs
    │   ├── config.resolved.json      # Profiling & evaluation protocol settings
    │   ├── evaluations.jsonl         # Per-iteration build, correctness & profiling results
    │   ├── prompt.txt                # Task specification & constraints
    │   ├── result.json               # Final summary result
    │   ├── trajectory.jsonl          # Complete multi-turn agent trajectory
    │   └── usage.json                # Token/step usage statistics
    ├── op_backup/                    # Intermediate candidate versions ({op}_version1..N)
    └── op_path_version_current/      # Final operator implementation & test script
```

---

<div align="center">

# CUDA Kernel: Coming soon

</div>
