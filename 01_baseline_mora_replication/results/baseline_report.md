# Frozen Reference Baseline Report: MoRA (GROUNDMoRE Test Split)
**Date**: 2026-11-17 11:40:35
**Status**: `FROZEN_REFERENCE_BASELINE`
**Model Checkpoint**: `MoRA/checkpoints/mora-ft-lisa7b`
**Vision Pretrained**: `MoRA/checkpoints/sam_vit_h_4b8939.pth`
**Test Manifest**: `MoRA/test_v2.json` (382 videos / 2,005 questions)
**Frame Strategy**: `Uniform Sampling (np.linspace, T=5)`
**Scores SHA-256**: `3d4e589a503eb62bbeb5f6db52a5fa0d60ebc39ee52873bab62668923a71dd2f`

## 1. Executive Performance Summary
- **Evaluated Samples**: 2002 / 2,005
- **Mean Jaccard Index (J)**: `0.5101`
- **Mean Boundary Measure (F)**: `0.5222`
- **Overall J&F Score**: `0.5161`
- **Paper Reference (f20, CVPR 2025)**: `0.5114`

## 2. Performance Breakdown by Question Reasoning Type
| Reasoning Type | Sample Count | Mean J (IoU) | Mean F (Boundary) | Mean J&F (Ours T=5) | Paper (f20) | Delta vs Paper |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Causal** | 596 | 0.4988 | 0.5118 | **0.5053** | 0.5003 | +0.0050 |
| **Sequential** | 480 | 0.5349 | 0.5459 | **0.5404** | 0.5503 | -0.0099 |
| **Counterfactual** | 452 | 0.5530 | 0.5617 | **0.5573** | 0.5620 | -0.0047 |
| **Descriptive** | 474 | 0.4580 | 0.4739 | **0.4659** | 0.4379 | +0.0280 |
| **OVERALL** | 2002 | 0.5101 | 0.5222 | **0.5161** | 0.5114 | +0.0047 |

## 3. Immutability & Preservation Rules
1. **Protected Benchmark**: These scores represent the frozen MoRA baseline.
2. **No Overwrite**: Any future ablation or SeViLA integration must write to dedicated folders (e.g. `experiments/` or `sevila_outputs/`).
3. **Zero Tuning on Test Split**: All future hyperparameter optimizations must occur strictly on `trainval_v2.json`.
