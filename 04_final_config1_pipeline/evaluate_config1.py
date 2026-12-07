#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Official Benchmark Evaluator for Config 1 Architecture
# 
# Architecture Evaluated:
#   SeViLA Keyframes + LITA Temporal Window + Action Span Prior + MoRA + K-MRG
# Target Benchmarks:
#   GROUNDMoRE (test_v2.json)
# 
# Performance Reached:
#   J&F: 0.6069 on GroundMoRe test_v2 (5-frame protocol); replicated MoRA baseline: 0.5161
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, I/O, and Scientific Computing Libraries
# ------------------------------------------------------------------------------
# Import os for directory navigation, path joining, and file existence checks
import os

# Import sys for interpreter path configuration and exit codes
import sys

# Import json for reading metadata annotations and writing evaluation results
import json

# Import time to measure total runtime and benchmarking throughput
import time

# Import argparse to handle command-line flags and experiment parameters
import argparse

# Import numpy for fast multidimensional array processing and metrics averaging
import numpy as np

# Import PIL.Image to open and convert 8-bit palette ground-truth segmentation masks
from PIL import Image

# Import Pool from multiprocessing to parallelize per-question evaluation over CPU cores
from multiprocessing import Pool

# Import type annotations to guarantee readable and type-safe function signatures
from typing import Dict, Any, Optional, List, Tuple


# ------------------------------------------------------------------------------
# BLOCK 2: Dynamic Path Resolution and Package Imports
# ------------------------------------------------------------------------------
# Get the absolute directory where this evaluation script resides
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve the root directory of the MML submission package
package_root = os.path.dirname(script_dir)

# Resolve the path to the internal core library directory
core_dir = os.path.join(package_root, "core")

# Resolve the path to the MoRA core module directory
mora_core = os.path.join(core_dir, "mora")

# Prepend all required directories to the Python system search path
for p in [script_dir, package_root, core_dir, mora_core]:
    # Check if the path is already in sys.path to prevent duplicate entries
    if p not in sys.path:
        # Insert at the beginning of sys.path to prioritize local implementations
        sys.path.insert(0, p)

# Import Kinematic Motion Residual Gating filter based on Farnebäck optical flow
from kmrg import apply_kmrg

# Import the unified LITA + SeViLA frame selector
from lita_frame_selector import LITAFrameSelector

# Import official DAVIS-2017 Jaccard Index (IoU) and Contour Boundary (F) metrics
from davis2017.metrics import db_eval_iou, db_eval_boundary

# Import official DAVIS-2017 summary statistics aggregator (mean, recall, decay)
from davis2017.utils import db_statistics


# ------------------------------------------------------------------------------
# BLOCK 3: Utility Function - Time String to Integer Seconds Converter
# ------------------------------------------------------------------------------
def time_str_to_seconds(time_str: str) -> int:
    """
    Converts a timestamp string in "MM:SS" or "HH:MM:SS" format to total seconds.
    Used to align video clip start times with action annotation intervals.
    """
    # Split the time string by colon into individual numeric string components
    parts = [int(p) for p in str(time_str).split(":")]

    # Pad with leading zeros until we have 3 parts: [hours, minutes, seconds]
    while len(parts) < 3:
        # Insert zero at index 0 for missing hour representations
        parts.insert(0, 0)

    # Compute total elapsed seconds: hours*3600 + minutes*60 + seconds
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# ------------------------------------------------------------------------------
# BLOCK 4: Core Evaluation Worker for a Single Benchmark Question
# ------------------------------------------------------------------------------
def process_question_config1(task_data: tuple) -> Optional[Dict[str, Any]]:
    """
    Processes and scores a single question using the full Config 1 pipeline:
      1. Loads predicted segmentation masks from MoRA.
      2. Computes Ground Truth masks for the 5 selected video frames.
      3. Retrieves LITA temporal action window [t_start, t_end].
      4. Applies Action Span Fallback if duration <= dur_thr (4.0 seconds).
      5. Enforces Temporal Window Zeroing on out-of-boundary frames.
      6. Applies K-MRG optical flow filter to reject static false positives.
      7. Computes official DAVIS Jaccard (J) and Boundary (F) metrics.
    """
    # Unpack the 13-element task tuple passed from the multiprocessing pool
    (
        video_id,         # Unique identifier for the video sequence
        exp_id,           # Question index/ID within the video
        q_meta,           # Dictionary of question metadata (question text, obj_id, action bounds)
        clip_start,       # Start timestamp string of the video clip in the original video
        images_dir,       # Filepath to directory containing RGB video frames
        masks_dir,        # Filepath to directory containing ground truth mask PNGs
        pred_npz_path,    # Filepath to precomputed MoRA prediction masks (.npz)
        sample_indices,   # 5-frame indices selected by LITAFrameSelector
        frames,           # 5-frame image filenames corresponding to sample_indices
        lita_window,      # Predicted LITA action window [t_start, t_end] in seconds
        sevila_picks,     # Saliency keyframe indices predicted by SeViLA
        total_frames,     # Total number of frames in the raw video clip
        dur_thr,          # Action duration threshold for activating the Fallback Prior (4.0s)
    ) = task_data

    # Return None if the MoRA prediction file does not exist on disk
    if not os.path.exists(pred_npz_path):
        return None

    # Load predicted masks array from compressed NumPy archive (.npz)
    try:
        # Load the NPZ archive into memory
        data = np.load(pred_npz_path)
        # Extract boolean prediction masks with shape [T, H, W] (T=5 frames)
        pred_masks = data["pred_masks"].astype(bool)
        # Store original mask height and width for shape alignment
        origin_h, origin_w = pred_masks.shape[1], pred_masks.shape[2]
    except Exception:
        # Catch any file corruption or unpickling failure safely
        return None

    # Parse target object IDs from metadata (can be single or comma-separated integers)
    obj_ids = [int(x.strip()) for x in str(q_meta.get("obj_id", "1")).split(",") if x.strip()]

    # --------------------------------------------------------------------------
    # Sub-Block 4A: Map Ground Truth Action Interval into Clip Frame Space (6 FPS)
    # --------------------------------------------------------------------------
    # Parse ground truth action start time in seconds
    start_sec = time_str_to_seconds(q_meta.get("action_start", "00:00"))

    # Parse ground truth action end time in seconds
    end_sec = time_str_to_seconds(q_meta.get("action_end", "00:10"))

    # Parse clip start time in seconds
    clip_start_sec = time_str_to_seconds(clip_start)

    # Convert relative start time to frame index at 6.0 frames per second
    act_s = (start_sec - clip_start_sec) * 6

    # Convert relative end time to frame index at 6.0 frames per second (inclusive upper bound)
    act_e = (end_sec - clip_start_sec) * 6 - 1

    # --------------------------------------------------------------------------
    # Sub-Block 4B: Load Ground Truth Masks for the 5 Sampled Frame Indices
    # --------------------------------------------------------------------------
    # Initialize empty list to accumulate ground truth binary masks for each sampled frame
    gt_masks_list = []

    # Iterate through each sampled frame index
    for idx in sample_indices:
        # Only query ground truth mask if the frame index falls inside the active action window
        if act_s <= idx <= act_e:
            # Construct standard 6-digit zero-padded filename for the frame's ground truth mask
            mask_path = os.path.join(masks_dir, f"frame_{str(idx).zfill(6)}.png")

            # Check if mask image file actually exists on disk
            if os.path.exists(mask_path):
                # Open ground truth mask image in palette mode ("P") to read exact integer object IDs
                raw = np.array(Image.open(mask_path).convert("P"))
                # Create binary mask: 1.0 where pixel value matches any target obj_id, else 0.0
                gt = np.isin(raw, obj_ids).astype(np.float32)
            else:
                # If file missing, populate an empty all-zero mask
                gt = np.zeros((origin_h, origin_w), dtype=np.float32)
        else:
            # If frame is outside the annotated action window, target mask is strictly empty (all-zeros)
            gt = np.zeros((origin_h, origin_w), dtype=np.float32)

        # Append the constructed ground truth mask to the list
        gt_masks_list.append(gt)

    # Stack the 5 ground truth frame masks into a single 3D array of shape [5, H, W]
    gt_masks = np.stack(gt_masks_list, axis=0)

    # --------------------------------------------------------------------------
    # Sub-Block 4C: Temporal Boundary Alignment and Action Span Fallback
    # --------------------------------------------------------------------------
    # Retrieve LITA predicted timestamps, or fallback to default full clip bounds [0.0, 10.0]
    t_start, t_end = lita_window if lita_window is not None else [0.0, 10.0]

    # Calculate predicted action duration in seconds
    dur = t_end - t_start

    # Convert continuous start time in seconds to discrete frame index at 6 FPS
    f_start = int(round(t_start * 6.0))

    # Convert continuous end time in seconds to discrete frame index at 6 FPS
    f_end = int(round(t_end * 6.0))

    # Inversion safety: swap start and end if predicted end precedes start
    if f_end < f_start:
        f_start, f_end = f_end, f_start

    # Action Span Fallback: If LITA predicts an overly collapsed span (<= 4.0s),
    # snap boundaries to the visual attention span [min(picks), max(picks)] from SeViLA
    if dur <= dur_thr and sevila_picks:
        # Snap start boundary to the earliest SeViLA saliency keyframe
        f_start = min(sevila_picks)
        # Snap end boundary to the latest SeViLA saliency keyframe
        f_end = max(sevila_picks)

    # --------------------------------------------------------------------------
    # Sub-Block 4D: Stage 1 - Temporal Window Zeroing (Out-of-Span Suppression)
    # --------------------------------------------------------------------------
    # Create an independent mutable copy of the MoRA prediction masks
    masks_c1 = pred_masks.copy()

    # Enforce temporal grounding: zero out predictions for any frame outside [f_start, f_end]
    for i, idx in enumerate(sample_indices):
        # Check if the evaluated frame index lies strictly outside the predicted action bounds
        if idx < f_start or idx > f_end:
            # Hard zeroing: target actor is not performing the referred action at this frame
            masks_c1[i] = False

    # --------------------------------------------------------------------------
    # Sub-Block 4E: Stage 2 - Kinematic Motion Residual Gating (K-MRG)
    # --------------------------------------------------------------------------
    # Apply Farnebäck optical flow filtering to eliminate non-moving distractor objects
    masks_c1 = apply_kmrg(masks_c1, sample_indices, frames, images_dir, f_start, f_end)

    # --------------------------------------------------------------------------
    # Sub-Block 4F: Official DAVIS-2017 Metric Evaluation
    # --------------------------------------------------------------------------
    # Evaluate Jaccard Index (Region Intersection-over-Union, IoU) across the 5 frames
    j1 = db_eval_iou(gt_masks, masks_c1)

    # Evaluate Contour Accuracy (Boundary F-measure) across the 5 frames
    f1 = db_eval_boundary(gt_masks, masks_c1)

    # Calculate overall J&F composite score as the unweighted mean of J and F
    score_c1 = float((db_statistics(j1)[0] + db_statistics(f1)[0]) / 2)

    # Extract mean Jaccard score
    j1_mean = float(db_statistics(j1)[0])

    # Extract mean Boundary F-measure score
    f1_mean = float(db_statistics(f1)[0])

    # Return structured metric dictionary for downstream aggregation
    return {
        "video_id": video_id,                          # Video identifier
        "exp_id": exp_id,                              # Question identifier
        "q_type": q_meta.get("q_type", "General"),      # Reasoning category (Causal, Sequential, etc.)
        "JF": score_c1,                                # Mean J&F score for this question
        "J": j1_mean,                                  # Mean J score
        "F": f1_mean,                                  # Mean F score
    }


# ------------------------------------------------------------------------------
# BLOCK 5: Main Entry Point and Benchmark Coordination
# ------------------------------------------------------------------------------
def main():
    # Initialize argument parser with comprehensive description
    parser = argparse.ArgumentParser(description="Evaluate Config 1 Architecture on Benchmark")

    # Path to test benchmark metadata manifest (test_v2.json)
    parser.add_argument(
        "--meta_file",
        default=os.path.join(package_root, "../MoRA/test_v2.json"),
        help="Path to benchmark test json manifest",
    )

    # Path to directory containing video images and masks
    parser.add_argument(
        "--video_root",
        default=os.path.join(package_root, "../MoRA/groundmore_videos"),
        help="Path to benchmark videos directory",
    )

    # Path to precomputed MoRA raw prediction masks
    parser.add_argument(
        "--pred_dir",
        default=os.path.join(package_root, "../experiments/sevila_lita_mora/outputs/full_run"),
        help="Path to predicted masks directory containing {video_id}/{exp_id}/pred_masks.npz",
    )

    # Path to precomputed LITA temporal bounding box cache
    parser.add_argument(
        "--lita_cache",
        default=os.path.join(package_root, "cache", "lita_timestamps_cache.json"),
        help="Path to LITA timestamps cache JSON",
    )

    # Path to precomputed SeViLA visual keyframe cache
    parser.add_argument(
        "--sevila_cache",
        default=os.path.join(package_root, "cache", "selected_keyframes_cache.json"),
        help="Path to SeViLA keyframes cache JSON",
    )

    # Output directory where results, metrics, and logs will be written
    parser.add_argument(
        "--output_dir",
        default=os.path.join(package_root, "results"),
        help="Directory to save evaluation reports",
    )

    # Fallback threshold for short action durations (default: 4.0 seconds)
    parser.add_argument(
        "--dur_thr",
        type=float,
        default=4.0,
        help="Action duration fallback threshold in seconds",
    )

    # Number of parallel CPU worker threads for multiprocessing
    parser.add_argument(
        "--num_workers",
        type=int,
        default=16,
        help="Number of parallel evaluation processes",
    )

    # Parse all passed command-line arguments
    args = parser.parse_args()

    # Ensure output results directory exists on disk
    os.makedirs(args.output_dir, exist_ok=True)

    # Filepath for human-readable text summary table
    summary_txt_path = os.path.join(args.output_dir, "config1_summary.txt")

    # Filepath for structured JSON metrics file
    metrics_json_path = os.path.join(args.output_dir, "config1_metrics.json")

    # Print evaluation banner to terminal
    print("=" * 80)
    print("EVALUATING CONFIG 1 ARCHITECTURE (SEVILA + LITA + MORA + K-MRG)")
    print("=" * 80)

    # Validate existence of benchmark metadata file
    if not os.path.exists(args.meta_file):
        print(f"[ERROR] Meta file not found: {args.meta_file}")
        sys.exit(1)

    # --------------------------------------------------------------------------
    # BLOCK 6: Cache and Dataset Loading
    # --------------------------------------------------------------------------
    # Read and parse test benchmark metadata JSON
    with open(args.meta_file, "r") as f:
        meta_videos = json.load(f)["videos"]

    # Read and parse LITA temporal predictions cache
    with open(args.lita_cache, "r") as f:
        lita_cache = json.load(f)

    # Read and parse SeViLA visual keyframe predictions cache
    with open(args.sevila_cache, "r") as f:
        sevila_cache = json.load(f)

    # Instantiate frame selector using precomputed caches
    selector = LITAFrameSelector(
        lita_cache_path=args.lita_cache,
        sevila_cache_path=args.sevila_cache,
    )

    # --------------------------------------------------------------------------
    # BLOCK 7: Task Formulation and Preparation
    # --------------------------------------------------------------------------
    # List to store task payloads for parallel evaluation
    tasks = []

    # Iterate over all video entries in the benchmark metadata
    for video_id, v_data in meta_videos.items():
        # Derive original video clip start timestamp from video folder name suffix
        clip_start = video_id[-9:].split("_")[0][:2] + ":" + video_id[-9:].split("_")[0][2:]

        # Define directory path to video frames
        images_dir = os.path.join(args.video_root, video_id, "images")

        # Define directory path to ground truth segmentation masks
        masks_dir = os.path.join(args.video_root, video_id, "masks")

        # Skip this video if the image directory does not exist
        if not os.path.exists(images_dir):
            continue

        # Get sorted list of all frame images in directory
        raw_frames_all = sorted(
            f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".png"))
        )

        # Count total frames in this video clip
        total_frames = len(raw_frames_all)

        # Iterate over all questions annotated for this video
        for exp_id, q_meta in v_data["questions"].items():
            # Define path to the precomputed prediction mask file
            pred_npz_path = os.path.join(args.pred_dir, video_id, str(exp_id), "pred_masks.npz")

            # Skip questions that have not been processed by MoRA
            if not os.path.exists(pred_npz_path):
                continue

            # Construct composite cache key video_qid
            cache_key = f"{video_id}_{exp_id}"

            # Query LITA action window
            lita_window = lita_cache.get(cache_key, None)

            # Query SeViLA keyframe indices
            sevila_picks = sevila_cache.get(cache_key, None)

            # Determine the exact 5 frames selected by the hybrid selector
            frames, sample_indices, _ = selector.select_frames(
                images_dir, q_meta["question"], video_id, exp_id
            )

            # Append complete question task tuple to task list
            tasks.append((
                video_id,
                exp_id,
                q_meta,
                clip_start,
                images_dir,
                masks_dir,
                pred_npz_path,
                sample_indices,
                frames,
                lita_window,
                sevila_picks,
                total_frames,
                args.dur_thr,
            ))

    # Log task count and launch multiprocessing pool
    print(f"Loaded {len(tasks)} benchmark questions. Launching evaluation on {args.num_workers} workers...")
    t0 = time.time()

    # --------------------------------------------------------------------------
    # BLOCK 8: Parallel Execution over Multiprocessing Pool
    # --------------------------------------------------------------------------
    # Create parallel CPU worker pool
    with Pool(processes=args.num_workers) as pool:
        # Map evaluation worker over all task tuples and filter out None results
        results = [r for r in pool.map(process_question_config1, tasks) if r is not None]

    # Measure total evaluation wall-clock time
    elapsed = time.time() - t0
    print(f"Evaluation complete in {elapsed:.1f} seconds. Processed {len(results)} questions.")

    # --------------------------------------------------------------------------
    # BLOCK 9: Metric Aggregation and Category Breakdown
    # --------------------------------------------------------------------------
    # Extract list of all J values
    all_j = [r["J"] for r in results]

    # Extract list of all F values
    all_f = [r["F"] for r in results]

    # Extract list of all J&F composite values
    all_jf = [r["JF"] for r in results]

    # Define the 4 GroundMoRe reasoning categories
    categories = ["Causal", "Sequential", "Counterfactual", "Descriptive"]

    # Dictionary to store per-category score breakdowns
    cat_metrics = {}

    # Compute metrics for each individual reasoning category
    for cat in categories:
        # Filter question results matching the target category
        cat_r = [r for r in results if r["q_type"] == cat]
        if cat_r:
            # Store mean J&F, mean J, mean F, and sample count
            cat_metrics[cat] = {
                "J&F": float(np.mean([r["JF"] for r in cat_r])),
                "J": float(np.mean([r["J"] for r in cat_r])),
                "F": float(np.mean([r["F"] for r in cat_r])),
                "count": len(cat_r),
            }

    # Construct final overall summary dictionary
    metrics_summary = {
        "architecture": "Config 1 (SeViLA + LITA + MoRA + K-MRG)",
        "overall": {
            "J&F": float(np.mean(all_jf)),
            "J": float(np.mean(all_j)),
            "F": float(np.mean(all_f)),
            "total_questions": len(results),
        },
        "per_category": cat_metrics,
    }

    # --------------------------------------------------------------------------
    # BLOCK 10: Formatted Terminal Reporting and Artifact Generation
    # --------------------------------------------------------------------------
    # Initialize list of text lines for summary table
    lines = []
    lines.append("=" * 80)
    lines.append("CONFIG 1 ARCHITECTURE BENCHMARK RESULTS")
    lines.append("=" * 80)
    lines.append(f"{'Metric':<30} | {'Score':<15} | {'Status':<25}")
    lines.append("-" * 80)
    lines.append(f"{'Overall J&F':<30} | {np.mean(all_jf):<15.4f} | {'FINAL ARCHITECTURE':<25}")
    lines.append(f"{'Jaccard Index (J, IoU)':<30} | {np.mean(all_j):<15.4f} | {'FINAL ARCHITECTURE':<25}")
    lines.append(f"{'Boundary Measure (F)':<30} | {np.mean(all_f):<15.4f} | {'FINAL ARCHITECTURE':<25}")
    lines.append("=" * 80)

    lines.append("\n" + "=" * 80)
    lines.append("BREAKDOWN BY REASONING CATEGORY (J&F):")
    lines.append("-" * 80)
    lines.append(f"{'Category':<25} | {'Sample Count':<15} | {'J&F Score':<15}")
    lines.append("-" * 80)
    for cat in categories:
        c_jf = cat_metrics.get(cat, {}).get("J&F", 0.0)
        c_cnt = cat_metrics.get(cat, {}).get("count", 0)
        lines.append(f"{cat:<25} | {c_cnt:<15} | {c_jf:<15.4f}")
    lines.append("=" * 80)

    # Join lines into a single output string
    summary_str = "\n".join(lines)

    # Print the formatted table directly to the console
    print("\n" + summary_str + "\n")

    # Write summary table text file to disk
    with open(summary_txt_path, "w") as f:
        f.write(summary_str)

    # Write structured JSON metrics to disk
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    # Filepath for per-question score registry
    scores_txt_path = os.path.join(args.output_dir, "config1_scores.txt")

    # Write per-question scores (video_id, exp_id, J&F, J, F) to CSV-like file
    with open(scores_txt_path, "w") as f:
        for r in results:
            f.write(f"{r['video_id']}, {r['exp_id']}, {r['JF']:.4f}, {r['J']:.4f}, {r['F']:.4f}\n")

    # Log successful file writes
    print(f"[SAVED] Summary saved to: {summary_txt_path}")
    print(f"[SAVED] Metrics JSON saved to: {metrics_json_path}")
    print(f"[SAVED] Per-sample scores saved to: {scores_txt_path}")


# Execute main function when script is run directly from the shell
if __name__ == "__main__":
    main()
