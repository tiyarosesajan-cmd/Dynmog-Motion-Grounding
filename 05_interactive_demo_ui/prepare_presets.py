#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Preset Generator for Interactive Demo Showcase
# 
# Purpose:
#   Prepares 3 diverse showcase presets representing key reasoning categories:
#     1. Sports Action: Basketball dribbling & shooting skills (Dynamic Multi-Actor)
#     2. Reading Action: Little girl reading a storybook (Fine-Grained Interaction)
#     3. Playful Action: Cat tracking moving graphics on a laptop screen (Non-Human Actor)
# 
# Outputs:
#   - input.mp4: Raw video sequence compiled at 6.0 FPS.
#   - annotated.mp4: Config 1 grounded video with glowing masks and status tags.
#   - metadata.json: Ground truth reasoning metadata and temporal boundaries.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Vision, and Scientific Computing Imports
# ------------------------------------------------------------------------------
# Import os for directory checks and path operations
import os

# Import sys to register submission module directories
import sys

# Import json to read benchmark ground truth and write preset manifests
import json

# Import OpenCV for frame reading and video compilation
import cv2

# Import NumPy for array manipulation and boolean mask conversions
import numpy as np

# Import PIL Image for image processing
from PIL import Image


# ------------------------------------------------------------------------------
# BLOCK 2: Dynamic Path Resolution and Module Imports
# ------------------------------------------------------------------------------
# Resolve directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve root package directory
pkg_root = os.path.dirname(script_dir)

# Resolve Config 1 pipeline directory
config1_dir = os.path.join(pkg_root, "04_final_config1_pipeline")

# Resolve core modules directory
core_dir = os.path.join(pkg_root, "core")

# Register directories in sys.path
for p in [pkg_root, config1_dir, core_dir, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import video processor for compilation and mask overlay rendering
from video_processor import VideoProcessor

# Import Kinematic Motion Residual Gating filter
from kmrg import apply_kmrg

# Import unified LITA + SeViLA frame selector
from lita_frame_selector import LITAFrameSelector


# ------------------------------------------------------------------------------
# BLOCK 3: Single Preset Compilation Function
# ------------------------------------------------------------------------------
def make_preset(
    video_id: str,        # Video folder name in benchmark
    exp_id: str,          # Question index string
    preset_name: str,     # Short identifier name for UI dropdown
    label: str,           # Descriptive title shown to evaluators
):
    """
    Assembles raw video frames into an MP4 video, runs Config 1 temporal and
    spatial grounding, renders annotated video with glowing masks, and saves metadata.
    """
    # Notify terminal of preset generation
    print(f"Preparing preset: {preset_name} ({video_id}_{exp_id})...")

    # Define target preset output directory
    preset_dir = os.path.join(script_dir, "presets", preset_name)

    # Ensure output directory exists
    os.makedirs(preset_dir, exist_ok=True)

    # Path to directory containing raw video frame images
    images_dir = os.path.join(pkg_root, "../MoRA/groundmore_videos", video_id, "images")
    if not os.path.exists(images_dir):
        images_dir = os.path.join(pkg_root, "groundmore_videos", video_id, "images")

    # Path to precomputed MoRA prediction mask archive (.npz)
    pred_npz = os.path.join(pkg_root, "../experiments/sevila_lita_mora/outputs/full_run", video_id, exp_id, "pred_masks.npz")
    if not os.path.exists(pred_npz):
        pred_npz = os.path.join(pkg_root, "results", video_id, exp_id, "pred_masks.npz")

    # Path to test benchmark metadata manifest
    meta_path = os.path.join(pkg_root, "../MoRA/test_v2.json")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(pkg_root, "test_v2.json")

    # Path to LITA timestamp cache
    lita_cache_path = os.path.join(pkg_root, "cache/lita_timestamps_cache.json")

    # Path to SeViLA keyframe cache
    sevila_cache_path = os.path.join(pkg_root, "cache/selected_keyframes_cache.json")

    # Read question metadata
    with open(meta_path) as f:
        q_meta = json.load(f)["videos"][video_id]["questions"][exp_id]

    # Read predicted LITA action window
    with open(lita_cache_path) as f:
        lita_w = json.load(f).get(f"{video_id}_{exp_id}", [0.0, 10.0])

    # Read predicted SeViLA keyframes
    with open(sevila_cache_path) as f:
        sevila_picks = json.load(f).get(f"{video_id}_{exp_id}", [])

    # Sort all raw frame filenames in chronological order
    raw_frames = sorted(f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".png")))

    # Total frames in clip
    total_frames = len(raw_frames)

    # --------------------------------------------------------------------------
    # Sub-Block 3A: Compile Raw Frames into input.mp4 Video
    # --------------------------------------------------------------------------
    # Read first image to obtain resolution
    first_img = cv2.imread(os.path.join(images_dir, raw_frames[0]))

    # Extract height and width
    h, w = first_img.shape[:2]

    # Filepath for compiled input video
    input_mp4_path = os.path.join(preset_dir, "input.mp4")

    # Define MP4V codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Initialize video writer at 6.0 FPS
    writer = cv2.VideoWriter(input_mp4_path, fourcc, 6.0, (w, h))

    # Accumulator for individual frame paths
    frame_paths = []

    # Write each image frame sequentially into video
    for f in raw_frames:
        f_p = os.path.join(images_dir, f)
        frame_paths.append(f_p)
        writer.write(cv2.imread(f_p))

    # Finalize and close video writer
    writer.release()
    print(f"  Created {input_mp4_path} ({total_frames} frames @ 6 FPS)")

    # --------------------------------------------------------------------------
    # Sub-Block 3B: Grounding and Spatial Mask Post-Processing
    # --------------------------------------------------------------------------
    # Load precomputed MoRA prediction masks
    data = np.load(pred_npz)

    # Extract boolean masks array [5, H, W]
    pred_masks = data["pred_masks"].astype(bool)

    # Instantiate frame selector
    selector = LITAFrameSelector(
        lita_cache_path=lita_cache_path,
        sevila_cache_path=sevila_cache_path,
    )

    # Select the 5 discrete evaluation frames
    frames, sample_indices, _ = selector.select_frames(images_dir, q_meta["question"], video_id, exp_id)

    # Parse LITA action boundaries in continuous seconds
    t_start, t_end = lita_w

    # Calculate duration
    dur = t_end - t_start

    # Convert to integer frame indices at 6 FPS
    f_start = int(round(t_start * 6.0))
    f_end = int(round(t_end * 6.0))

    # Inversion check
    if f_end < f_start:
        f_start, f_end = f_end, f_start

    # Check whether Action Span Fallback Prior was triggered (duration <= 4.0s)
    used_fallback = False
    if dur <= 4.0 and sevila_picks:
        f_start = min(sevila_picks)
        f_end = max(sevila_picks)
        used_fallback = True

    # Duplicate prediction masks for post-processing
    masks_c1 = pred_masks.copy()

    # Zero out masks outside active action interval
    for i, idx in enumerate(sample_indices):
        if idx < f_start or idx > f_end:
            masks_c1[i] = False

    # Apply Farnebäck optical flow K-MRG filter to remove static clutter
    masks_c1 = apply_kmrg(masks_c1, sample_indices, frames, images_dir, f_start, f_end)

    # --------------------------------------------------------------------------
    # Sub-Block 3C: Render Annotated Output Video
    # --------------------------------------------------------------------------
    # Destination path for annotated MP4 video
    annotated_mp4_path = os.path.join(preset_dir, "annotated.mp4")

    # Instantiate video processor
    vp = VideoProcessor()

    # Render video with green masks and action tags
    vp.render_annotated_video(
        frame_paths=frame_paths,
        sample_indices=sample_indices,
        masks=masks_c1,
        f_start=f_start,
        f_end=f_end,
        output_video_path=annotated_mp4_path,
        fps=6.0,
    )
    print(f"  Rendered {annotated_mp4_path}")

    # --------------------------------------------------------------------------
    # Sub-Block 3D: Save Preset Metadata Manifest
    # --------------------------------------------------------------------------
    # Construct metadata dictionary
    metadata = {
        "preset_name": preset_name,
        "label": label,
        "video_id": video_id,
        "exp_id": exp_id,
        "question": q_meta["question"],
        "answer": q_meta.get("answer", "Target Entity"),
        "q_type": q_meta["q_type"],
        "action_start_sec": f_start / 6.0,
        "action_end_sec": f_end / 6.0,
        "total_duration_sec": total_frames / 6.0,
        "used_fallback": used_fallback,
        "sample_indices": sample_indices,
        "input_video": input_mp4_path,
        "annotated_video": annotated_mp4_path,
    }

    # Write metadata JSON to preset directory
    with open(os.path.join(preset_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Log completion
    print(f"  Preset {preset_name} ready!")


# ------------------------------------------------------------------------------
# BLOCK 4: Main Execution Function
# ------------------------------------------------------------------------------
def main():
    # Define specifications for the 3 curated showcase presets
    presets = [
        ("9KhJO4UloIE_0404_0414", "1", "basketball", "Sports Action: Basketball Skills"),
        ("gReGmQwSEu0_0812_0816", "1", "girl_book", "Reading Action: Little Girl Reading Book"),
        ("EtH9Yllzjcc_0055_0100", "1", "cat_screen", "Playful Action: Cat Tracking Laptop Screen"),
    ]

    # Build each preset sequentially
    for vid, eid, pname, label in presets:
        make_preset(vid, eid, pname, label)


# Script entry point
if __name__ == "__main__":
    main()
