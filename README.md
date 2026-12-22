<div align="center">

# AscendGym Optimized Operators

### *Official Re-Evaluated AscendC Kernel Implementations & Agent Trajectories*

Powered by **`Seshat-kernel-suite-v1`** on **[AscendGYM](https://slai-aitp-admin.github.io/AscendGYM/#/)**

[![Benchmark](https://img.shields.io/badge/Benchmark-AscendGYM-0ea5e9?style=for-the-badge)](https://slai-aitp-admin.github.io/AscendGYM/#/)
[![Agent](https://img.shields.io/badge/Agent-Seshat--kernel--suite--v1-6366f1?style=for-the-badge)](.)
[![Operators](https://img.shields.io/badge/Operators-13-10b981?style=for-the-badge)](#benchmark-summary)
[![Peak Speedup](https://img.shields.io/badge/Peak%20Speedup-1.810x-f59e0b?style=for-the-badge)](#benchmark-summary)
[![Re--eval GM](https://img.shields.io/badge/Re--eval%20GM-1.1925x-3b82f6?style=for-the-badge)](#highlights)
[![Platform](https://img.shields.io/badge/Target-Ascend%20NPU%20(AscendC)-ef4444?style=for-the-badge)](#what-are-ascend-operators)
[![License](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=for-the-badge)](LICENSE)

<br />

[Highlights](#highlights) •
[What Are Ascend Operators?](#what-are-ascend-operators) •
[Benchmark Summary](#benchmark-summary) •
[Repository Structure](#repository-structure) •
[AscendGYM](https://slai-aitp-admin.github.io/AscendGYM/#/) •
[CUDA Kernel](#cuda-kernel-coming-soon)

</div>

---

## Highlights

> Based on the **official AscendGYM Batch 1 independent re-evaluation** (`2026-12-14`, ModelArts / SandboxFusion · Ascend910 · CANN 9.0.1 · `msprof` 8 runs = 3 warmup + 5 timed). Only operators with **re-evaluated speedup ≥ 1.000×** are included (**13 operators**).

| Included Operators (≥ 1.0×) | Peak Speedup | Included GM / Mean | Official Re-eval GM (15/17) | Candidate Backups |
| :---: | :---: | :---: | :---: | :---: |
| **13** | **1.810×** (`clipped_swiglu`) | **1.2332×** / **1.261×** | **1.1925×** *(STS@50M: 27.877)* | **155** |

---

## What Are Ascend Operators?

> **什么是 Ascend 算子？**

**Ascend Operators (Ascend 算子)** are the core compute kernels executed on **Huawei Ascend AI Processors (NPUs)** under the **CANN (Compute Architecture for Neural Networks)** software stack. Much like CUDA kernels on NVIDIA GPUs, Ascend operators—written in **AscendC**—execute tensor primitives directly on the NPU's **AI Core** (Vector, Cube, and Scalar units).

In modern LLM and Mixture-of-Experts (MoE) architectures, memory-bandwidth-bound and fusion-sensitive operators—such as `RMSNorm`, `SwiGLU`, `RoPE`, `SparseFlashAttention`, `MLAProlog`, and `MoETokenUnpermute`—dominate end-to-end inference and training latency. By co-optimizing **host tiling** and **device AscendC pipelines**, `Seshat-kernel-suite-v1` achieves **1.008× – 1.810×** officially re-evaluated speedups over clean baseline kernels.

---

## Benchmark Summary

> Latency unit: **µs**. Values below are taken directly from the official AscendGYM independent re-evaluation report (`2026-12-14`).

| # | Operator | Version | Baseline (µs) | Re-eval (µs) | Re-eval Speedup | Visual | Stable Median | 5× Retest | Opt Time | Source |
| :-: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `clipped_swiglu` | `v4` | 11.679 | 6.451 | **1.810×** | `████████████████` | — | 4/5 Mixed | 46m 15s | [Open](clipped_swiglu_S1.810x/) |
| 2 | `fused_gdn_gating` | `v7` | 7.603 | 4.322 | **1.759×** | `████████████████` | — | 4/5 Anomaly | 2h 43m 43s | [Open](fused_gdn_gating_S1.759x/) |
| 3 | `sparse_flash_attention` | `v4` | 28.400 | 18.963 | **1.498×** | `█████████████░░░` | **1.510×** | 5/5 Complete | 1h 51m 21s | [Open](sparse_flash_attention_S1.498x/) |
| 4 | `moe_token_unpermute` | `v11` | 8.069 | 5.469 | **1.475×** | `█████████████░░░` | **1.454×** | 5/5 Complete | 1h 40m 26s | [Open](moe_token_unpermute_S1.475x/) |
| 5 | `interleave_rope` | `v6` | 19.527 | 15.005 | **1.301×** | `████████████░░░░` | — | 4/5 Anomaly | 1h 10m 12s | [Open](interleave_rope_S1.301x/) |
| 6 | `qkv_rms_norm_rope_cache` | `v10` | 14.530 | 11.999 | **1.211×** | `███████████░░░░░` | **1.217×** | 5/5 Complete | 4h 52m 51s | [Open](qkv_rms_norm_rope_cache_S1.211x/) |
| 7 | `hc_post` | `v6` | 9.530 | 8.289 | **1.150×** | `██████████░░░░░░` | — | 4/5 Mixed | 2h 18m 41s | [Open](hc_post_S1.150x/) |
| 8 | `mla_prolog` | `v3` | 37.108 | 34.914 | **1.063×** | `█████████░░░░░░░` | **1.006×** | 5/5 Complete | 1h 05m 56s | [Open](mla_prolog_S1.063x/) |
| 9 | `hc_pre_sinkhorn` | `v3` | 8.136 | 7.688 | **1.058×** | `█████████░░░░░░░` | **1.057×** | 5/5 Complete | 2h 55m 34s | [Open](hc_pre_sinkhorn_S1.058x/) |
| 10 | `moe_fused_topk` | `v6` | 10.807 | 10.472 | **1.032×** | `█████████░░░░░░░` | **1.074×** | 5/5 Complete | 1h 43m 45s | [Open](moe_fused_topk_S1.032x/) |
| 11 | `moe_gating_top_k` | `v2` | 6.356 | 6.266 | **1.014×** | `█████████░░░░░░░` | **0.996×** | 5/5 Complete | 2h 05m 28s | [Open](moe_gating_top_k_S1.014x/) |
| 12 | `swi_glu` | `v7` | 5.611 | 5.563 | **1.009×** | `█████████░░░░░░░` | — | 4/5 Mixed | 1h 08m 00s | [Open](swi_glu_S1.009x/) |
| 13 | `rms_norm` | `v4` | 11.526 | 11.436 | **1.008×** | `█████████░░░░░░░` | **0.991×** | 5/5 Complete | 3h 04m 02s | [Open](rms_norm_S1.008x/) |

<sub>**Notes:**</sub><br />
<sub>• `5/5 Complete`: passed all 5 additional stability retests; `4/5 Mixed`: same source had both pass and correctness failure across retests; `4/5 Anomaly`: retest included other invalid/device-anomaly results.</sub><br />
<sub>• Four operators from the original 17-op batch are excluded because their official re-evaluated speedup was below `1.0×` or lacked a valid paired measurement: `recurrent_gated_delta_rule` (`0.990×`), `lightning_indexer` (`0.928×`), `add_rms_norm` (correctness failed), and `rope_with_sin_cos_cache` (baseline failed).</sub><br />
<sub>• Official full-batch summary (`2026-12-14`): Declared best GM = **`1.1925×`** (15/17), budget-constrained best GM = **`1.2182×`** (14/17), 5× stable retest GM = **`1.1478×`** (8/17), raw tokens = `57.224M`. `Opt Time` is the per-operator trajectory `elapsed_seconds` (13 included ops: total `27h 26m 21s`, mean `2h 06m 38s`).</sub>

---

## Repository Structure

```text
.
├── LICENSE                           # MITNC-1.0 (MIT + NO CLAUDE) License
├── MANIFEST.json                     # Machine-readable summary of all 13 operators
├── README.md                         # Project overview & official re-evaluation table
├── README.txt                        # Package manifest note
└── {op}_S{speedup}x/                 # One directory per operator (re-eval speedup >= 1.0x)
    ├── META.json                     # Operator metadata & official re-evaluation metrics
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
