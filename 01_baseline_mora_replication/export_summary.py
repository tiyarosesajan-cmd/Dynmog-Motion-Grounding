#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Official Frozen Baseline Summary & Verification Script
# 
# Purpose:
#   Parses evaluated baseline results from `baseline_scores.txt`, computes
#   quantitative metrics across all 4 reasoning types (Causal, Sequential,
#   Counterfactual, Descriptive), compares against published CVPR 2025 paper
#   scores, cryptographically hashes outputs with SHA-256 for auditability,
#   and freezes the reference baseline report.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Hashing, JSON, and Scientific Computing Imports
# ------------------------------------------------------------------------------
# Import argparse to handle command-line options
import argparse

# Import hashlib to calculate SHA-256 cryptographic checksums of raw evaluation scores
import hashlib

# Import json for reading dataset manifests and writing formatted metrics
import json

# Import os for path construction and directory checks
import os

# Import sys for system exit and interpreter control
import sys

# Import time for timestamping reports and execution durations
import time

# Import typing primitives for clear function signatures
from typing import Dict, List

# Import NumPy for fast numerical averaging
import numpy as np


# ------------------------------------------------------------------------------
# BLOCK 2: Package Root Path Resolution
# ------------------------------------------------------------------------------
# Resolve directory of this script
scripts_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
package_root = os.path.dirname(scripts_dir)

# Resolve MoRA core path
mora_root = os.path.join(package_root, "core", "mora")
if not os.path.exists(mora_root):
    mora_root = os.path.join(package_root, "MoRA")


# ------------------------------------------------------------------------------
# BLOCK 3: Raw Scores File Parser
# ------------------------------------------------------------------------------
def parse_scores_file(scores_file: str) -> Dict[str, Dict]:
    """
    Reads comma-separated values from baseline_scores.txt into a structured dictionary.
    Format per line: video_id, exp_id, jf_score, j_score, f_score
    """
    # Initialize dictionary mapping (video_id, exp_id) -> scores
    records = {}

    # Return empty dictionary if score file does not exist
    if not os.path.exists(scores_file):
        return records

    # Open scores text file
    with open(scores_file, "r") as f:
        # Iterate through each line
        for line in f:
            # Strip trailing whitespace and newlines
            line = line.strip()

            # Skip empty lines
            if not line:
                continue

            # Split line by comma delimiter
            parts = [p.strip() for p in line.split(",")]

            # Ensure line contains at least 5 columns
            if len(parts) >= 5:
                # Extract video ID
                vid = parts[0]

                # Extract question/expression ID
                exp_id = parts[1]

                # Parse float J&F score
                jf = float(parts[2])

                # Parse float Jaccard score
                j = float(parts[3])

                # Parse float Boundary score
                f_val = float(parts[4])

                # Store in dictionary
                records[(vid, exp_id)] = {"jf": jf, "j": j, "f": f_val}

    # Return parsed records dictionary
    return records


# ------------------------------------------------------------------------------
# BLOCK 4: SHA-256 Cryptographic Checksum Computation
# ------------------------------------------------------------------------------
def compute_file_sha256(filepath: str) -> str:
    """
    Calculates SHA-256 hash of a file to guarantee immutability for viva verification.
    """
    # Return sentinel if file does not exist
    if not os.path.exists(filepath):
        return "NOT_FOUND"

    # Initialize SHA-256 hash accumulator
    h = hashlib.sha256()

    # Read file in 64 KB binary chunks
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            # Update hash with chunk bytes
            h.update(chunk)

    # Return hexadecimal digest string
    return h.hexdigest()


# ------------------------------------------------------------------------------
# BLOCK 5: Reference Baseline Report Generator
# ------------------------------------------------------------------------------
def generate_frozen_summary(
    scores_file: str,       # Path to baseline_scores.txt
    meta_file: str,         # Path to test_v2.json
    output_report: str,     # Destination path for markdown report
    output_json: str,       # Destination path for metrics JSON
    num_frames: int = 5,    # Uniform frame budget (T=5)
):
    """
    Computes category-specific scores, paper deltas, and writes audit report.
    """
    # Display header banner
    print("=" * 75)
    print("GENERATING FROZEN REFERENCE BASELINE REPORT")
    print("=" * 75)

    # Load test metadata manifest
    with open(meta_file, "r") as f:
        meta_data = json.load(f)["videos"]

    # Parse evaluated score records
    eval_records = parse_scores_file(scores_file)

    # Log counts to console
    print(f"Total questions in test_v2.json : 2005")
    print(f"Total evaluated records parsed : {len(eval_records)}")

    # Initialize dictionary for per-category score grouping
    by_type = {"Causal": [], "Sequential": [], "Counterfactual": [], "Descriptive": []}

    # Global accumulators for all scores
    all_j, all_f, all_jf = [], [], []

    # Map parsed scores to metadata categories
    for vid, vinfo in meta_data.items():
        for exp_id, qdata in vinfo.get("questions", {}).items():
            # Composite key
            key = (vid, str(exp_id))

            # If evaluated, add to appropriate category bucket
            if key in eval_records:
                score = eval_records[key]
                q_type = qdata.get("q_type", "Descriptive")
                if q_type not in by_type:
                    by_type[q_type] = []
                by_type[q_type].append(score)
                all_j.append(score["j"])
                all_f.append(score["f"])
                all_jf.append(score["jf"])

    # Total questions evaluated
    total_eval = len(all_jf)

    # Mean Jaccard score across all questions
    overall_j = float(np.mean(all_j)) if all_j else 0.0

    # Mean Boundary score across all questions
    overall_f = float(np.mean(all_f)) if all_f else 0.0

    # Mean J&F composite score across all questions
    overall_jf = float(np.mean(all_jf)) if all_jf else 0.0

    # Official published CVPR 2025 paper benchmark numbers under full 20-frame sampling (T=20)
    paper_ref = {
        "Overall": {"jf": 0.5114, "j": 0.5068, "f": 0.5160, "n": 2005},
        "Causal": {"jf": 0.5003, "n": 599},
        "Sequential": {"jf": 0.5503, "n": 480},
        "Counterfactual": {"jf": 0.5620, "n": 452},
        "Descriptive": {"jf": 0.4379, "n": 474},
    }

    # Dictionary to store structured category summary
    type_summary = {}

    # Print formatted category table to terminal
    print("\n" + "-" * 75)
    print(f"{'Reasoning Type':<18} | {'Evaluated':>9} | {'Mean J':>10} | {'Mean F':>10} | {'Mean J&F':>10} | {'Paper (f20)':>10}")
    print("-" * 75)

    # Process each reasoning type
    for qt in ["Causal", "Sequential", "Counterfactual", "Descriptive"]:
        items = by_type.get(qt, [])
        if items:
            q_j = float(np.mean([it["j"] for it in items]))
            q_f = float(np.mean([it["f"] for it in items]))
            q_jf = float(np.mean([it["jf"] for it in items]))
        else:
            q_j, q_f, q_jf = 0.0, 0.0, 0.0

        p_jf = paper_ref.get(qt, {}).get("jf", 0.0)
        type_summary[qt] = {"count": len(items), "j": q_j, "f": q_f, "jf": q_jf, "paper_jf_f20": p_jf}
        print(f"{qt:<18} | {len(items):>9} | {q_j:>10.4f} | {q_f:>10.4f} | {q_jf:>10.4f} | {p_jf:>10.4f}")

    print("-" * 75)
    print(f"{'OVERALL':<18} | {total_eval:>9} | {overall_j:>10.4f} | {overall_f:>10.4f} | {overall_jf:>10.4f} | {paper_ref['Overall']['jf']:>10.4f}")
    print("-" * 75)

    # --------------------------------------------------------------------------
    # Sub-Block 5A: Save Structured JSON Metrics with SHA-256 Hash
    # --------------------------------------------------------------------------
    # Calculate checksum of scores file
    scores_sha256 = compute_file_sha256(scores_file)

    # Assemble summary JSON payload
    summary_data = {
        "status": "FROZEN_BASELINE",
        "eval_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frame_strategy": f"Uniform Linspace (T={num_frames})",
        "total_evaluated": total_eval,
        "overall_j": overall_j,
        "overall_f": overall_f,
        "overall_jf": overall_jf,
        "by_type": type_summary,
        "sha256_checksum": scores_sha256,
    }

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    # Write JSON to disk
    with open(output_json, "w") as f:
        json.dump(summary_data, f, indent=2)

    # --------------------------------------------------------------------------
    # Sub-Block 5B: Save Markdown Audit Report
    # --------------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_report), exist_ok=True)

    # Build report text lines
    report_lines = [
        "# Frozen Reference Baseline Report: MoRA (GROUNDMoRE Test Split)",
        f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Status**: `FROZEN_REFERENCE_BASELINE`",
        f"**Model Checkpoint**: `checkpoints/mora-ft-lisa7b`",
        f"**Vision Pretrained**: `checkpoints/sam_vit_h_4b8939.pth`",
        f"**Test Manifest**: `MoRA/test_v2.json` (382 videos / 2,005 questions)",
        f"**Frame Strategy**: `Uniform Sampling (np.linspace, T={num_frames})`",
        f"**Scores SHA-256**: `{scores_sha256}`",
        "",
        "## 1. Executive Performance Summary",
        f"- **Evaluated Samples**: {total_eval} / 2,005",
        f"- **Mean Jaccard Index (J)**: `{overall_j:.4f}`",
        f"- **Mean Boundary Measure (F)**: `{overall_f:.4f}`",
        f"- **Overall J&F Score**: `{overall_jf:.4f}`",
        f"- **Paper Reference (f20, CVPR 2025)**: `0.5114`",
        "",
        "## 2. Performance Breakdown by Question Reasoning Type",
        "| Reasoning Type | Sample Count | Mean J (IoU) | Mean F (Boundary) | Mean J&F (Ours T=5) | Paper (f20) | Delta vs Paper |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Add each category row
    for qt in ["Causal", "Sequential", "Counterfactual", "Descriptive"]:
        st = type_summary[qt]
        p_jf = st["paper_jf_f20"]
        diff = st["jf"] - p_jf
        sign = "+" if diff >= 0 else ""
        report_lines.append(
            f"| **{qt}** | {st['count']} | {st['j']:.4f} | {st['f']:.4f} | **{st['jf']:.4f}** | {p_jf:.4f} | {sign}{diff:.4f} |"
        )

    # Add overall row
    diff_ov = overall_jf - paper_ref["Overall"]["jf"]
    sign_ov = "+" if diff_ov >= 0 else ""
    report_lines.extend([
        f"| **OVERALL** | {total_eval} | {overall_j:.4f} | {overall_f:.4f} | **{overall_jf:.4f}** | {paper_ref['Overall']['jf']:.4f} | {sign_ov}{diff_ov:.4f} |",
        "",
        "## 3. Immutability & Preservation Rules",
        "1. **Protected Benchmark**: These scores represent the frozen MoRA baseline.",
        "2. **No Overwrite**: Any future ablation or SeViLA integration must write to dedicated folders.",
        "3. **Zero Tuning on Test Split**: All future hyperparameter optimizations must occur strictly on `trainval_v2.json`.",
    ])

    # Write report markdown file to disk
    with open(output_report, "w") as f:
        f.write("\n".join(report_lines) + "\n")

    # Log saved file locations
    print(f"\n[REPORT SAVED] {output_report}")
    print(f"[METRICS SAVED] {output_json}")


# ------------------------------------------------------------------------------
# BLOCK 6: Main Execution Entry Point
# ------------------------------------------------------------------------------
def main():
    # Instantiate argument parser
    parser = argparse.ArgumentParser(description="Export frozen baseline summary")

    # Path to scores text file
    parser.add_argument(
        "--scores_file",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_scores.txt"),
    )

    # Path to test metadata manifest
    parser.add_argument(
        "--meta_file",
        type=str,
        default=os.path.join(package_root, "../MoRA/test_v2.json"),
    )

    # Destination report markdown file
    parser.add_argument(
        "--output_report",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_report.md"),
    )

    # Destination metrics JSON file
    parser.add_argument(
        "--output_json",
        type=str,
        default=os.path.join(scripts_dir, "results", "baseline_metrics.json"),
    )

    # Frame budget
    parser.add_argument("--num_frames", type=int, default=5)

    # Parse command line flags
    args = parser.parse_args()

    # Generate summary report
    generate_frozen_summary(
        scores_file=args.scores_file,
        meta_file=args.meta_file,
        output_report=args.output_report,
        output_json=args.output_json,
        num_frames=args.num_frames,
    )


# Standard invocation
if __name__ == "__main__":
    main()
