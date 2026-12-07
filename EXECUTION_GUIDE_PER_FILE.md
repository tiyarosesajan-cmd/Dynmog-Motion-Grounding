# DynMoG: Dynamic Motion Grounding
## Master Execution Manual: Commands per Individual File & Script

**Course:** Multimodal Machine Learning (DATA404) -- AY 2026  
**Institution:** School of Engineering and Technology, Vidyashilp University  
**Course Instructor:** Prof. Minati Rath (Associate Professor)  
**Team Members:**
- **Sachin**
- **Tiya**
- **Vaidhav**

---

## 0. Environment Setup & Global Paths

Run from the root directory (`MML_Code_Submission`):

```bash
# 1. Create and activate conda environment
conda create -n groundmore python=3.10 -y
conda activate groundmore

# 2. Install dependencies
pip install -r requirements.txt

# 3. Export workspace root and sub-modules to PYTHONPATH
export PYTHONPATH="$(pwd):$(pwd)/core:$(pwd)/core/mora:$PYTHONPATH"
```

---

## 1. Baseline MoRA Replication (`01_baseline_mora_replication/`)

### `01_baseline_mora_replication/evaluate_baseline.py` [Master Runner]
Evaluates the official MoRA-LISA-7B baseline across all 2,005 test samples under uniform $T=5$ sampling:
```bash
cd 01_baseline_mora_replication
python3 evaluate_baseline.py \
    --video_root /path/to/groundmore_videos \
    --meta_file /path/to/test_v2.json \
    --checkpoint ../checkpoints/mora-ft-lisa7b \
    --sam_checkpoint ../checkpoints/sam_vit_h_4b8939.pth \
    --output_dir outputs/ \
    --result_file results/baseline_scores.txt \
    --report_file results/baseline_report.md \
    --summary_json results/baseline_metrics.json \
    --num_frames 5 \
    --precision bf16
```
> **Dry-Run Mode:** If outputs already exist, add `--dry_run` to compute metrics without invoking GPU inference:
> ```bash
> python3 evaluate_baseline.py --dry_run
> ```

### `01_baseline_mora_replication/core_mora_evaluator.py` [Inference Engine]
Low-level MoRA inference executing internal `[LOC]` sigmoid probability thresholding:
```bash
cd 01_baseline_mora_replication
python3 core_mora_evaluator.py \
    --version ../checkpoints/mora-ft-lisa7b \
    --vision_pretrained ../checkpoints/sam_vit_h_4b8939.pth \
    --video_root /path/to/groundmore_videos \
    --meta_file /path/to/test_v2.json \
    --output_dir outputs/ \
    --result_file results/baseline_scores.txt \
    --num_frames 5 \
    --use_loc_refine \
    --loc_threshold 0.5 \
    --seg_only
```

### `01_baseline_mora_replication/export_summary.py` [Report Tool]
Aggregates per-expression score logs across Causal, Sequential, Counterfactual, and Descriptive types:
```bash
cd 01_baseline_mora_replication
python3 export_summary.py \
    --scores_file results/baseline_scores.txt \
    --meta_file /path/to/test_v2.json \
    --output_report results/baseline_report.md \
    --output_json results/baseline_metrics.json \
    --num_frames 5
```

---

## 2. SeViLA Keyframe Ablation (`02_sevila_mora_ablation/`)

### `02_sevila_mora_ablation/extract_sevila_keyframes.py` [Extractor]
Extracts Top-$K$ question-conditioned keyframes using BLIP-2 Q-Former cross-attention:
```bash
cd 02_sevila_mora_ablation
python3 extract_sevila_keyframes.py \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --output_cache results/selected_keyframes_cache.json \
    --num_candidates 32 \
    --top_k 5 \
    --device cuda
```

### `02_sevila_mora_ablation/evaluate_groundmore_sevila.py` [Evaluator]
Evaluates MoRA when fed SeViLA's cached non-uniform keyframes:
```bash
cd 02_sevila_mora_ablation
python3 evaluate_groundmore_sevila.py \
    --version ../checkpoints/mora-ft-lisa7b \
    --vision_pretrained ../checkpoints/sam_vit_h_4b8939.pth \
    --video_root /path/to/groundmore_videos \
    --meta_file /path/to/test_v2.json \
    --sevila_cache results/selected_keyframes_cache.json \
    --output_dir outputs/ \
    --result_file results/sevila_mora_results.txt \
    --num_frames 5 \
    --seg_only
```

### `02_sevila_mora_ablation/mora_sevila_selector.py` [Helper Module]
*Library module providing candidate frame interpolation and cross-attention ranking. Imported internally.*

---

## 3. LITA Temporal Grounding (`03_lita_temporal_grounding/`)

### `03_lita_temporal_grounding/download_lita_checkpoint.sh` [Downloader]
Downloads the 13B reasoning model weights from HuggingFace:
```bash
cd 03_lita_temporal_grounding
bash download_lita_checkpoint.sh
```

### `03_lita_temporal_grounding/extract_lita_timestamps.py` [Extractor]
Generates natural language action intervals $[t_{\text{start}}, t_{\text{end}}]$ with 4-bit quantization:
```bash
cd 03_lita_temporal_grounding
python3 extract_lita_timestamps.py \
    --model_path ../checkpoints/lita-vicuna-v1-3-13b \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --output_cache results/lita_timestamps_cache.json \
    --load_4bit \
    --num_frames 16 \
    --fps 6.0
```

### `03_lita_temporal_grounding/evaluate_lita_stage_c.py` [Stage C Evaluator]
Evaluates spatiotemporal grounding with strict LITA temporal window zeroing:
```bash
cd 03_lita_temporal_grounding
python3 evaluate_lita_stage_c.py \
    --version ../checkpoints/mora-ft-lisa7b \
    --vision_pretrained ../checkpoints/sam_vit_h_4b8939.pth \
    --video_root /path/to/groundmore_videos \
    --meta_file /path/to/test_v2.json \
    --lita_cache results/lita_timestamps_cache.json \
    --sevila_cache ../02_sevila_mora_ablation/results/selected_keyframes_cache.json \
    --output_dir outputs/full_run/ \
    --result_file results/lita_scores.txt \
    --num_frames 5 \
    --seg_only
```

### `03_lita_temporal_grounding/lita_frame_selector.py` [Helper Module]
*Library module handling temporal window parsing and keyframe index allocation. Imported internally.*

---

## 4. Final SOTA Config 1 Pipeline (`04_final_config1_pipeline/`)

### `04_final_config1_pipeline/download_checkpoints.sh` [Downloader]
Downloads all weights required for Config 1 (`sam_vit_h_4b8939.pth`, LITA-13B, and MoRA):
```bash
cd 04_final_config1_pipeline
bash download_checkpoints.sh
```

### `04_final_config1_pipeline/download_lita_checkpoint.sh` [Downloader]
Downloads or verifies only the LITA 13B model weights:
```bash
cd 04_final_config1_pipeline
bash download_lita_checkpoint.sh
```

### `04_final_config1_pipeline/run_config1_pipeline.sh` [One-Click SOTA Reproducer]
Executes the full pipeline and reproduces the winning **0.6069 J&F** benchmark score:
```bash
cd 04_final_config1_pipeline
bash run_config1_pipeline.sh
```

### `04_final_config1_pipeline/evaluate_config1.py` [Master Evaluator]
Multi-core benchmark evaluation running Action Span Fallback ($\Delta t \le 4.0\text{s}$) and Kinematic Motion Residual Gating (K-MRG):
```bash
cd 04_final_config1_pipeline
python3 evaluate_config1.py \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --pred_dir /path/to/pred_masks_dir \
    --lita_cache cache/lita_timestamps_cache.json \
    --sevila_cache cache/selected_keyframes_cache.json \
    --output_dir results/ \
    --dur_thr 4.0 \
    --num_workers 16
```

### `04_final_config1_pipeline/extract_lita_timestamps.py` [Extractor]
Generates temporal interval cache specifically for Config 1:
```bash
cd 04_final_config1_pipeline
python3 extract_lita_timestamps.py \
    --model_path ../checkpoints/lita-vicuna-v1-3-13b \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --output_cache cache/lita_timestamps_cache.json \
    --load_4bit
```

### `04_final_config1_pipeline/extract_sevila_keyframes.py` [Extractor]
Generates visual attention keyframe cache specifically for Config 1:
```bash
cd 04_final_config1_pipeline
python3 extract_sevila_keyframes.py \
    --meta_file /path/to/test_v2.json \
    --video_root /path/to/groundmore_videos \
    --output_cache cache/selected_keyframes_cache.json \
    --num_candidates 32 \
    --top_k 5
```

### `04_final_config1_pipeline/kmrg.py` [Kinematic Module]
*Library module evaluating dense Farneback optical flow ($\mu_{\text{fg}} / \mu_{\text{bg}}$) to eliminate static distractor masks. Imported by `evaluate_config1.py`.*

### `04_final_config1_pipeline/lita_frame_selector.py` [Span Prior Module]
*Library module that checks $\Delta t \le 4.0\text{s}$ and anchors windows to $[\min(\text{peaks}), \max(\text{peaks})]$. Imported by `evaluate_config1.py`.*

---

## 5. Interactive Demo Web Application (`05_interactive_demo_ui/`)

### `05_interactive_demo_ui/run_demo.sh` [One-Click Launcher]
Starts the Gradio web server with registered paths on `http://127.0.0.1:7860`:
```bash
cd 05_interactive_demo_ui
bash run_demo.sh
```

### `05_interactive_demo_ui/app.py` [Main Dashboard App]
Direct Python launch command for the Gradio interface:
```bash
cd 05_interactive_demo_ui
python3 app.py
```

### `05_interactive_demo_ui/prepare_presets.py` [Preset Generator]
Generates/refreshes the 3 pre-computed zero-latency showcase clips in `presets/`:
```bash
cd 05_interactive_demo_ui
python3 prepare_presets.py
```

### Supporting Modules in `05_interactive_demo_ui/`:
- `deep_model_backend.py`: Loads MoRA-7B and SAM ViT-H on GPU for real-time inference on uploaded videos.
- `video_processor.py`: Ingests video clips, resamples to 6.0 FPS, and composites green segmentation overlays.
- `visualizer.py`: Generates interval HTML badges, keyframe filmstrips, and K-MRG telemetry.

---

## 6. Master Summary Quick-Reference Table

| Script / File | Type | Primary Command | Primary Role / Benchmark Output |
| :--- | :--- | :--- | :--- |
| `evaluate_baseline.py` | Runner | `python3 evaluate_baseline.py --num_frames 5` | Baseline Replication (0.5161 J&F) |
| `core_mora_evaluator.py` | Engine | `python3 core_mora_evaluator.py --use_loc_refine` | MoRA inference & `[LOC]` refine zeroing |
| `export_summary.py` | Tool | `python3 export_summary.py --scores_file ...` | Formats scores into markdown & JSON |
| `extract_sevila_keyframes.py` | Extractor | `python3 extract_sevila_keyframes.py --top_k 5` | Extracts Q-Former visual keyframes |
| `evaluate_groundmore_sevila.py` | Runner | `python3 evaluate_groundmore_sevila.py` | SeViLA ablation evaluation (0.4557 J&F) |
| `download_lita_checkpoint.sh` | Shell | `bash download_lita_checkpoint.sh` | Downloads LITA Vicuna-13B weights |
| `extract_lita_timestamps.py` | Extractor | `python3 extract_lita_timestamps.py --load_4bit` | Predicts $[t_{\text{start}}, t_{\text{end}}]$ windows |
| `evaluate_lita_stage_c.py` | Runner | `python3 evaluate_lita_stage_c.py` | Stage C temporal zeroing (0.5567 J&F) |
| `download_checkpoints.sh` | Shell | `bash download_checkpoints.sh` | Downloads SAM ViT-H & all weights |
| `run_config1_pipeline.sh` | Shell | `bash run_config1_pipeline.sh` | Reproduces winning SOTA (0.6069 J&F) |
| `evaluate_config1.py` | Runner | `python3 evaluate_config1.py --dur_thr 4.0` | Config 1 evaluator with K-MRG |
| `run_demo.sh` | Shell | `bash run_demo.sh` | Launches Gradio web app at `:7860` |
| `app.py` | Web App | `python3 app.py` | Interactive presentation dashboard |
| `prepare_presets.py` | Tool | `python3 prepare_presets.py` | Pre-computes 3 showcase presets |
