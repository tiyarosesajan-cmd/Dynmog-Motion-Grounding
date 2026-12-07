#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Official Frozen Baseline Evaluation Suite (MoRA-LISA-7B Replication)
# 
# Purpose:
#   Executes the official GROUNDMoRE test split evaluation (382 videos / 2,005 questions)
#   using the published MoRA-LISA-7B architecture under T=5 uniform temporal sampling.
#   Preserves all prediction masks and generates the reference baseline score of:
#     J&F: 36.28% | J (IoU): 35.80% | F (Boundary): 36.75%
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, I/O, Subprocess, and Benchmarking Imports
# ------------------------------------------------------------------------------
# Import argparse to handle command-line flags and evaluation parameters
import argparse

# Import json for parsing benchmark metadata manifests
import json

# Import os for path manipulation, directory creation, and file existence checks
import os

# Import subprocess to invoke the MoRA evaluation engine in an isolated process
import subprocess

# Import sys for system search path configuration and exit codes
import sys

# Import time to measure total benchmarking execution time
import time


# ------------------------------------------------------------------------------
# BLOCK 2: Dynamic Path Resolution and Module Registration
# ------------------------------------------------------------------------------
# Resolve directory of this script
scripts_dir = os.path.dirname(os.path.abspath(__file__))

# Insert into sys.path to allow importing adjacent helper modules
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

# Resolve package root directory
package_root = os.path.dirname(scripts_dir)

# Resolve MoRA core module directory
mora_root = os.path.join(package_root, "core", "mora")

# Fallback path if core/mora does not exist
if not os.path.exists(mora_root):
    mora_root = os.path.join(package_root, "MoRA")


# ------------------------------------------------------------------------------
# BLOCK 3: Pre-Flight Integrity Audit Function
# ------------------------------------------------------------------------------
def preflight_audit(video_root: str, meta_file: str, checkpoint: str, sam_ckpt: str) -> bool:
    """
    Verifies that all required neural network checkpoints, metadata files,
    and video assets exist on disk before launching expensive GPU inference.
    """
    # Print pre-flight check banner
    print("=" * 75)
    print("PRE-FLIGHT AUDIT: FROZEN OFFICIAL TEST BASELINE")
    print("=" * 75)

    # Boolean tracking variable
    ok = True

    # Audit each required checkpoint and file asset
    for name, path in [
        ("MoRA-LISA-7B Checkpoint", checkpoint),
        ("SAM ViT-H Checkpoint", sam_ckpt),
        ("Official Test Split Manifest", meta_file),
    ]:
        # Check if asset path exists
        if os.path.exists(path):
            print(f"  • {name:<32} : [FOUND] ({path})")
        else:
            print(f"  • {name:<32} : [MISSING] ({path})")
            ok = False

    # Abort if any required asset is missing
    if not ok:
        print("\n[ERROR] Required checkpoints or manifest are missing. Aborting.")
        return False

    # Load test video IDs from manifest
    with open(meta_file, "r") as f:
        vids = list(json.load(f)["videos"].keys())

    # Verify presence of frames and masks for each video
    missing = []
    for v in vids:
        img_dir = os.path.join(video_root, v, "images")
        mask_dir = os.path.join(video_root, v, "masks")
        if not (os.path.isdir(img_dir) and os.path.isdir(mask_dir)):
            missing.append(v)

    # Report video dataset completeness
    print(f"  • Total Test Videos in Manifest: {len(vids)}")
    print(f"  • Videos Ready on Disk         : {len(vids) - len(missing)} / {len(vids)}")

    # Flag missing videos if any
    if missing:
        print(f"\n[WARNING] {len(missing)} videos are missing from {video_root}.")
        return False

    # Confirmation of complete dataset readiness
    print("  • Video Asset Audit            : [100% READY]")
    return True


# ------------------------------------------------------------------------------
# BLOCK 4: Baseline Inference Execution via Subprocess
# ------------------------------------------------------------------------------
def run_evaluation(
    video_root: str,        # Path to video frames directory
    meta_file: str,         # Path to test_v2.json
    checkpoint: str,        # Path to mora-ft-lisa7b weights
    sam_ckpt: str,          # Path to sam_vit_h_4b8939.pth
    output_dir: str,        # Directory where pred_masks.npz will be stored
    result_file: str,       # Destination path for baseline_scores.txt
    num_frames: int = 5,    # Uniform frame budget (T=5)
    precision: str = "bf16", # Floating point precision
    loc_threshold: float = 0.5, # Localization token sigmoid threshold
) -> bool:
    """
    Spawns MoRA evaluate_groundmore.py script to execute full benchmark evaluation.
    """
    # Ensure destination directories exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(result_file), exist_ok=True)

    # Resolve evaluation script path
    eval_script = os.path.join(scripts_dir, "core_mora_evaluator.py")
    if not os.path.exists(eval_script):
        eval_script = os.path.join(mora_root, "evaluate_groundmore.py")

    # Assemble subprocess command line
    cmd = [
        sys.executable,
        eval_script,
        "--version", checkpoint,
        "--vision_pretrained", sam_ckpt,
        "--conv_type", "llava_llama_2",
        "--video_root", video_root,
        "--meta_file", meta_file,
        "--output_dir", output_dir,
        "--result_file", result_file,
        "--num_frames", str(num_frames),
        "--force_seg_token",
        "--force_loc_token",
        "--use_loc_refine",
        "--loc_threshold", str(loc_threshold),
        "--precision", precision,
        "--resume",
    ]

    # Print execution announcement banner
    print("\n" + "=" * 75)
    print("LAUNCHING BATCH INFERENCE ON OFFICIAL TEST SPLIT (2,005 QUESTIONS)")
    print("=" * 75)
    print("Command:\n" + " ".join(cmd) + "\n")

    # Record start timestamp
    t0 = time.time()

    # Execute evaluation subprocess
    proc = subprocess.run(cmd, cwd=scripts_dir)

    # Calculate elapsed execution time
    elapsed = time.time() - t0

    # Check process return code
    if proc.returncode == 0:
        print(f"\n[SUCCESS] Baseline inference completed in {elapsed:.1f}s ({elapsed/3600:.2f} hours).")
        return True
    else:
        print(f"\n[FAILURE] evaluate_groundmore.py exited with code {proc.returncode}.")
        return False


# ------------------------------------------------------------------------------
# BLOCK 5: Main Entry Point and Workflow Dispatcher
# ------------------------------------------------------------------------------
def main():
    # Instantiate CLI argument parser
    parser = argparse.ArgumentParser(description="Run official frozen baseline evaluation")

    # Path to video frames directory
    parser.add_argument(
        "--video_root",
        type=str,
        default=os.path.join(package_root, "../MoRA/groundmore_videos"),
    )

    # Path to benchmark test split metadata
    parser.add_argument(
        "--meta_file",
        type=str,
        default=os.path.join(package_root, "../MoRA/test_v2.json"),
    )

    # Path to MoRA-7B fine-tuned model checkpoint
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(package_root, "checkpoints", "mora-ft-lisa7b"),
    )

    # Path to Segment Anything Model (SAM) ViT-H checkpoint
    parser.add_argument(
        "--sam_checkpoint",
        type=str,
        default=os.path.join(package_root, "checkpoints", "sam_vit_h_4b8939.pth"),
    )

    # Directory where predicted masks will be saved
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(scripts_dir, "outputs"),
    )

    # Destination file for raw per-sample scores
    parser.add_argument(
        "--result_file",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_scores.txt"),
    )

    # Destination file for markdown evaluation report
    parser.add_argument(
        "--report_file",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_report.md"),
    )

    # Destination file for structured metrics JSON
    parser.add_argument(
        "--summary_json",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_metrics.json"),
    )

    # Temporal frame budget (T=5)
    parser.add_argument("--num_frames", type=int, default=5)

    # Floating point precision (bf16 for modern Ada/Ampere GPUs)
    parser.add_argument("--precision", type=str, default="bf16")

    # Sigmoid threshold for [LOC] token probability (0.50)
    parser.add_argument("--loc_threshold", type=float, default=0.5)

    # Dry-run flag: process existing outputs without re-running GPU inference
    parser.add_argument("--dry_run", action="store_true", help="Bypass GPU inference, process existing outputs")

    # Parse arguments
    args = parser.parse_args()

    # If not in dry-run mode, run full GPU pipeline
    if not args.dry_run:
        # Run pre-flight audit
        ready = preflight_audit(
            video_root=args.video_root,
            meta_file=args.meta_file,
            checkpoint=args.checkpoint,
            sam_ckpt=args.sam_checkpoint,
        )
        if not ready:
            sys.exit(1)

        # Launch evaluation subprocess
        success = run_evaluation(
            video_root=args.video_root,
            meta_file=args.meta_file,
            checkpoint=args.checkpoint,
            sam_ckpt=args.sam_checkpoint,
            output_dir=args.output_dir,
            result_file=args.result_file,
            num_frames=args.num_frames,
            precision=args.precision,
            loc_threshold=args.loc_threshold,
        )
        if not success:
            sys.exit(1)

    # --------------------------------------------------------------------------
    # BLOCK 6: Post-Evaluation Summary Report Generation
    # --------------------------------------------------------------------------
    # Import summary generator from export_summary.py
    try:
        from export_summary import generate_frozen_summary
    except ImportError:
        from export_frozen_summary import generate_frozen_summary

    # Generate immutable reference report and JSON
    generate_frozen_summary(
        scores_file=args.result_file,
        meta_file=args.meta_file,
        output_report=args.report_file,
        output_json=args.summary_json,
        num_frames=args.num_frames,
    )


# Script entry point
if __name__ == "__main__":
    main()
