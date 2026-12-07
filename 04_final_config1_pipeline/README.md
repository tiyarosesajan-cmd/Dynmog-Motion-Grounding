# Config 1 Architecture: SeViLA + LITA + MoRA + K-MRG
**High-Performance Spatiotemporal Reasoning and Motion-Grounded Video Segmentation**  
**Official Release Package for Teammates & External Benchmarking**

---

## 1. System Overview & Architecture

Config 1 is the final integrated architecture combining temporal reasoning with visual kinematics:

```
                            CONFIG 1 ARCHITECTURE PIPELINE
                            
    [Video Frames + Natural Language Query]
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
 [Stage 1: LITA]               [Stage 2: SeViLA]
 Language Temporal Reasoning   Visual Saliency Attention
 Action Window [t_s, t_e]      Visual Peaks: {p_1, p_2, p_3}
       │                               │
       └───────────────┬───────────────┘
                       ▼
       [Visual Action Span Fallback]
       • If Duration <= 4.0s (under-segmented/point timestamp):
         Expands window to [min(p_i), max(p_i)]
                       │
                       ▼
       [Optimal 5-Keyframe Selection]
       • Anchor 0 (t = 0), Keyframes 1,2,3 (Inside Window), Anchor 4 (t = N-1)
                       │
                       ▼
       [Stage 3: MoRA Reasoning Segmenter]
       • LISA-7B + SAM ViT-H in --seg_only mode
       • Predicts binary spatial masks on keyframes
                       │
                       ▼
       [Stage 4: K-MRG Kinematic Optical Flow Gating]
       • Computes Farneback dense optical flow on interior keyframes
       • Zeros out static clutter & distractor masks:
         Suppressed when mu_bg > 0.6 and (mu_fg / mu_bg) < 0.15
                       │
                       ▼
       [Final Output: 0.6069 J&F Benchmark Performance]
```

---

## 2. Official Benchmark Results (GROUNDMoRE test_v2)

Evaluated across all **2,005 test questions** (382 videos):

| Metric | Score | Status |
| :--- | :---: | :---: |
| **Overall J&F** | **0.6069** | **FINAL PIPELINE** |
| **Jaccard Index (J, IoU)** | **0.6016** | **FINAL PIPELINE** |
| **Boundary Measure (F)** | **0.6121** | **FINAL PIPELINE** |

### Breakdown by Question Reasoning Type (J&F)
| Category | Evaluated Count | J&F Score |
| :--- | :---: | :---: |
| **Causal** | 599 | **0.5883** |
| **Sequential** | 480 | **0.6272** |
| **Counterfactual** | 452 | **0.6749** |
| **Descriptive** | 474 | **0.5449** |
| **OVERALL** | **2,005** | **0.6069** |

---

## 3. Quickstart & Setup Guide

### Step 1: Environment Setup
```bash
conda create -n groundmore python=3.10 -y
conda activate groundmore

# Install PyTorch (CUDA 12.1 or your matching CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install package dependencies
pip install -r requirements.txt
```

### Step 2: Download Model Weights
Checkpoints are excluded from the zip to keep it lightweight. Run the automated downloader:
```bash
bash scripts/download_checkpoints.sh
```
This downloads:
1. `sam_vit_h_4b8939.pth` (2.56 GB)
2. `lita-vicuna-v1-3-13b` (HuggingFace repo)
3. `mora-ft-lisa7b` (HuggingFace repo)

*(If you already have these checkpoints on your system, simply symlink them inside the `checkpoints/` directory).*

### Step 3: Run Master Benchmark Evaluation
```bash
# Evaluates Config 1 across your benchmark in parallel (16 CPU workers)
python3 scripts/evaluate_config1.py \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --pred_dir /path/to/pred_masks_dir \
    --output_dir results/ \
    --num_workers 16
```

---

## 4. Directory Structure

```
Config1_Spatiotemporal_Pipeline/
├── README_CONFIG1.md                  # This master guide
├── requirements.txt                   # Complete dependencies
├── scripts/
│   ├── run_config1_pipeline.sh        # One-click master runner
│   ├── download_checkpoints.sh        # Automatic downloader for weights
│   ├── evaluate_config1.py            # Master Config 1 benchmark evaluation script
│   ├── lita_frame_selector.py         # Frame selector with Action Span Fallback
│   ├── kmrg.py                        # Standalone Farneback optical flow motion gating
│   ├── extract_lita_timestamps.py     # Stage 1: LITA timestamp extractor
│   └── extract_sevila_keyframes.py    # Stage 2: SeViLA keyframe extractor
├── core/
│   ├── lita/                          # LITA model source & conversation library
│   ├── llava/                         # LLaVA multi-modal foundation
│   ├── mora/                          # MoRA architecture, SAM wrapper, and DAVIS metrics
│   └── sevila/                        # SeViLA localizer interface
├── cache/
│   ├── lita_timestamps_cache.json     # Pre-extracted LITA timestamps (2,005 entries)
│   └── selected_keyframes_cache.json  # Pre-extracted SeViLA keyframes (2,005 entries)
└── results/
    ├── config1_summary.txt            # Benchmark summary table (0.6069 J&F)
    └── config1_metrics.json           # Per-category metrics JSON
```
