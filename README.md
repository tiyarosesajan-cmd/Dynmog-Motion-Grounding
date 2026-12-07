# DynMoG: Dynamic Motion Grounding

**Training-free pipeline for motion-grounded video reasoning.** Given a video and a reasoning question ("Who flips the pages of the book while standing?"), DynMoG finds *when* the action happens and segments *who* does it, pixel by pixel. It does this by chaining SeViLA, LITA and MoRA-SAM with an optical-flow gate.

Course project for Multimodal Machine Learning (DATA404), Vidyashilp University, 2026. Team: Sachin, Tiya and Vaidhav.

---

## Problem

Referring video object segmentation usually assumes an appearance description ("the person in red"). The GroundMoRe benchmark (MoRA, CVPR 2025) instead asks **causal, sequential, counterfactual and descriptive** questions about **untrimmed** clips. A model has to work out who acts, **when** they act (the target is often visible only part of the time) and **where** they are, as a mask.

The MoRA baseline does all three inside a single 7B model, and its temporal `[LOC]` head is poorly calibrated. We asked how far we could get by **decoupling time from space** using specialised, frozen foundation models.

## Demo

`05_interactive_demo_ui/` is a Gradio app (`bash 05_interactive_demo_ui/run_demo.sh`, then open http://127.0.0.1:7860) with three preset clips and a live-upload mode.

> _Screenshots and GIF: add here._
> Note: the live-upload path runs MoRA + SAM + K-MRG on uniformly sampled frames. It does not run SeViLA or LITA. The presets replay precomputed results from the full pipeline; their videos aren't included in this repo.

## Architecture

```mermaid
flowchart LR
  V[Video at 6 FPS + question] --> S[SeViLA localizer<br/>EVA ViT-G + Q-Former + Flan-T5-XL<br/>top-5 of 32 frames]
  V --> L[LITA-13B in 4-bit<br/>t_start, t_end]
  S --> FS[Frame selector<br/>frame 0 + 3 in-window + frame N-1]
  L --> FS
  FS --> M[MoRA LISA-7B + SAM ViT-H<br/>masks on 5 frames]
  M --> Z[Temporal zeroing<br/>LITA window, or SeViLA span if LITA <= 4 s]
  Z --> K[K-MRG<br/>Farneback flow gate]
  K --> O[Masks + DAVIS J and F]
```

1. **Keyframes (SeViLA).** The localizer scores 32 candidate frames by P("yes") for "does this frame answer the question?" and keeps the top 5.
2. **Temporal grounding (LITA-13B).** LITA predicts an action window `[t_start, t_end]`.
3. **Action span fallback.** If LITA's window is ≤ 4.0 s (it often collapses on short verbs such as "flips"), the window becomes the span of SeViLA's keyframes.
4. **Segmentation (MoRA + SAM ViT-H).** MoRA's `[SEG]` token prompts SAM on the 5 selected frames.
5. **Temporal zeroing.** Masks outside the window are set to empty.
6. **K-MRG (Kinematic Motion Residual Gating).** A mask is dropped when background flow μ_bg > 0.6 px and the ratio μ_fg / μ_bg < 0.15. The intent is to remove static distractors during camera motion.

The models don't fit on one 20 GB GPU together, so each stage runs separately and caches its output (`*_cache.json`, `pred_masks.npz`).

## Repository layout

| Folder | Contents |
|---|---|
| `01_baseline_mora_replication/` | MoRA baseline (uniform T=5, `[LOC]` refine), frozen config, results |
| `02_sevila_mora_ablation/` | SeViLA keyframe extraction, plus MoRA on those keyframes |
| `03_lita_temporal_grounding/` | LITA timestamp extraction, plus the Stage C evaluator |
| `04_final_config1_pipeline/` | Final pipeline: frame selector, fallback, `kmrg.py`, `evaluate_config1.py`, caches, results |
| `05_interactive_demo_ui/` | Gradio demo |
| `core/` | Vendored upstream code (MoRA/LISA, LLaVA, LITA, SAM, SeViLA wrapper, DAVIS metrics). See `THIRD_PARTY_NOTICES.md` |
| `EXECUTION_GUIDE_PER_FILE.md` | Command for every script |

## Tech stack

PyTorch · Hugging Face Transformers 4.31 · bitsandbytes (4-bit) · LAVIS (SeViLA / BLIP-2) · SAM ViT-H · CLIP ViT-L/14 · OpenCV (Farneback optical flow) · DAVIS 2017 evaluation toolkit · Gradio · NVIDIA RTX 4000 Ada (20 GB)

## Setup and run

```bash
conda create -n groundmore python=3.10 -y
conda activate groundmore
# install torch/torchvision for your CUDA version first
pip install -r requirements.txt

# weights (SAM ViT-H, MoRA-LISA-7B, LITA-13B) -> checkpoints/
bash 04_final_config1_pipeline/download_checkpoints.sh

# data: GroundMoRe test split -> data/test_v2.json, data/groundmore_videos/
```

**Score the final pipeline.** This needs MoRA's predicted masks in `outputs/`. The SeViLA and LITA caches are already included.
```bash
bash 04_final_config1_pipeline/run_config1_pipeline.sh
```

Commands to regenerate each stage (keyframes, timestamps and masks) are in `EXECUTION_GUIDE_PER_FILE.md`.

## Results

GroundMoRe `test_v2` (382 videos, 2,005 questions), **5-frame evaluation protocol**, J&F (higher is better):

| Stage | J&F | Causal | Seq. | Counterf. | Descr. | Result file |
|---|---|---|---|---|---|---|
| MoRA baseline (uniform T=5)\* | 0.5161 | 0.5053 | 0.5404 | 0.5573 | 0.4659 | `01_.../results/baseline_metrics.json` |
| SeViLA keyframes + MoRA | 0.4557 | 0.4432 | 0.4748 | 0.5168 | 0.3970 | `02_.../results/sevila_mora_scores.txt` |
| + LITA window + zeroing | 0.5567 | 0.5442 | 0.5957 | 0.5973 | 0.4942 | `03_.../results/lita_temporal_refined_metrics.json` |
| + span fallback | 0.6048 | 0.5860 | 0.6260 | 0.6714 | 0.5436 | (no result file kept) |
| **+ K-MRG (final)** | **0.6069** | **0.5883** | **0.6272** | **0.6749** | **0.5449** | `04_.../results/config1_metrics.json` |

\*The baseline covers 2,002 of the 2,005 questions.

The final pipeline is **+9.1 J&F points** above our replicated baseline. The MoRA paper reports 0.5114 J&F with its own 20-frame protocol.

**How to read these numbers.** Each configuration is scored on the 5 frames it selects. In the DAVIS metric, an empty prediction on an empty ground-truth frame scores 1.0. Part of the gain therefore comes from correctly predicting *where the actor is absent* (temporal zeroing), not only from better masks. The fallback is used on most questions: LITA windows are ≤ 4 s for 1,564 of 2,005. K-MRG adds 0.002 J&F, which is untested for significance. A full-frame evaluation is listed under future work.

## Limitations and future work

- Evaluate on every annotated frame (or the official protocol), and report active and inactive frames separately.
- Tune thresholds (4.0 s, 0.60, 0.15) on `trainval` only.
- K-MRG computes flow between keyframes that can be far apart, and could suppress an actor the camera is tracking. Replace it with ego-motion-compensated residual flow (homography plus RAFT).
- Propagate masks across all frames with SAM 2 instead of 5 keyframes.
- Latency: three large models run in sequence.
- Harder cases: look-alike actors, small actors, motion blur.

## Acknowledgements

MoRA / GroundMoRe (Deng et al., CVPR 2025), SeViLA (Yu et al., NeurIPS 2023), LITA (Huang et al., ECCV 2024), Segment Anything (Kirillov et al., ICCV 2023), BLIP-2, LLaVA, LISA and the DAVIS 2017 evaluation toolkit. Vendored code keeps its original licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). `core/lita` is under the NVIDIA Source Code License-NC (non-commercial use only).
