#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: LITA + SeViLA Hybrid Frame Selector (Experiment C / Config 1)
# 
# Purpose:
#   Unites LITA's macro-temporal action localization [t_start, t_end] with 
#   SeViLA's micro-visual keyframe cross-attention peaks.
#   Constructs a 5-frame budget (T=5) for MoRA consisting of:
#     - Frame 0: Global video start anchor (t = 0)
#     - Frames 1, 2, 3: High-saliency keyframes filtered inside LITA's action span
#     - Frame 4: Global video end anchor (t = N - 1)
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard Library and Numerical Processing Imports
# ------------------------------------------------------------------------------
# Import the operating system module to verify cache file paths and list frame directories
import os

# Import system module for platform-level path manipulations if needed
import sys

# Import json parser to load precomputed timestamp and keyframe caches from disk
import json

# Import numpy for linearly spaced index interpolation and array conversions
import numpy as np

# Import type annotations to enforce clear function signatures for viva defense
from typing import List, Tuple, Dict, Optional


# ------------------------------------------------------------------------------
# BLOCK 2: LITAFrameSelector Class Definition and Cache Initialization
# ------------------------------------------------------------------------------
class LITAFrameSelector:
    """
    Intelligent temporal-visual frame selection agent that translates continuous
    action timestamps into discrete frame indices aligned with SeViLA saliency peaks.
    """

    def __init__(
        self,
        # Path to precomputed LITA temporal bounding boxes [t_start, t_end]
        lita_cache_path: Optional[str] = "experiments/sevila_lita_mora/results/lita_timestamps_cache.json",
        # Path to precomputed SeViLA cross-attention keyframe indices
        sevila_cache_path: Optional[str] = "experiments/sevila_mora/results/selected_keyframes_cache.json",
        # Frame rate of the input video benchmark (GroundMoRe is strictly 6.0 FPS)
        fps: float = 6.0
    ):
        # Store video FPS to convert continuous seconds (t) to discrete frame numbers (f = t * fps)
        self.fps = fps

        # In-memory dictionary holding video_id_qid -> [t_start, t_end]
        self.lita_cache: Dict[str, List[float]] = {}

        # In-memory dictionary holding video_id_qid -> [kf_idx_1, kf_idx_2, ...]
        self.sevila_cache: Dict[str, List[int]] = {}

        # ----------------------------------------------------------------------
        # Sub-Block 2A: Load Precomputed LITA Action Localization Cache
        # ----------------------------------------------------------------------
        # Verify that the LITA cache file exists on disk before attempting to read
        if lita_cache_path and os.path.exists(lita_cache_path):
            try:
                # Open and parse the JSON cache containing predicted action time boundaries
                with open(lita_cache_path, "r") as f:
                    # Assign the parsed dictionary to the instance attribute
                    self.lita_cache = json.load(f)
                # Log the number of successfully loaded LITA entries
                print(f"[LITAFrameSelector] Loaded {len(self.lita_cache)} LITA timestamp entries.")
            except Exception as e:
                # Catch any parsing or I/O error to avoid crashing the pipeline
                print(f"[LITAFrameSelector] Warning loading LITA cache: {e}")

        # ----------------------------------------------------------------------
        # Sub-Block 2B: Load Precomputed SeViLA Keyframe Cache
        # ----------------------------------------------------------------------
        # Verify that the SeViLA cache file exists on disk before reading
        if sevila_cache_path and os.path.exists(sevila_cache_path):
            try:
                # Open and parse the JSON cache containing top-4 visual keyframe peaks
                with open(sevila_cache_path, "r") as f:
                    # Assign the parsed dictionary to the instance attribute
                    self.sevila_cache = json.load(f)
                # Log the number of successfully loaded SeViLA entries
                print(f"[LITAFrameSelector] Loaded {len(self.sevila_cache)} SeViLA keyframe entries.")
            except Exception as e:
                # Catch any parsing or I/O error gracefully
                print(f"[LITAFrameSelector] Warning loading SeViLA cache: {e}")

    # --------------------------------------------------------------------------
    # BLOCK 3: Frame Selection Orchestration Method
    # --------------------------------------------------------------------------
    def select_frames(
        self,
        # Directory containing individual RGB frame images (.jpg or .png)
        images_dir: str,
        # Natural language query describing the target action or referent
        question: str,
        # Unique identifier of the video sequence
        video_id: str = "",
        # Unique identifier of the query within the video sequence
        question_id: str = "",
        # Number of candidate frames evaluated by SeViLA (default: 32)
        num_candidates: int = 32,
        # Total frame budget allocated for MoRA spatio-temporal reasoning (T=5)
        top_k: int = 5
    ) -> Tuple[List[str], List[int], str]:
        """
        Selects top_k frames using a 3-tier hierarchical strategy:
          Tier 1: LITA [t_start, t_end] + SeViLA saliency peaks + Boundary Anchors
          Tier 2: SeViLA Saliency peaks + Boundary Anchors (Fallback)
          Tier 3: Uniform temporal sampling across entire video (Ultimate Fallback)
        """
        # Collect and sort all image filenames from the video directory
        raw_frames = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        # Count the total number of frames available in the physical directory
        total_frames = len(raw_frames)

        # Safety check: if no images are present in the folder, return empty lists
        if total_frames == 0:
            return [], [], "empty"

        # Construct unique composite cache key matching the JSON cache format
        cache_key = f"{video_id}_{question_id}" if video_id and question_id else video_id

        # ======================================================================
        # BLOCK 4: Tier 1 - LITA Temporal Window Grounding + SeViLA Saliency
        # ======================================================================
        # Check if the query has precomputed LITA temporal bounding boxes
        if cache_key in self.lita_cache:
            # Unpack predicted continuous start and end timestamps in seconds
            t_start, t_end = self.lita_cache[cache_key]

            # Convert continuous start time in seconds to discrete frame index (clamped to [0, total_frames - 1])
            f_start = max(0, min(total_frames - 1, int(round(t_start * self.fps))))

            # Convert continuous end time in seconds to discrete frame index (clamped to [0, total_frames - 1])
            f_end = max(0, min(total_frames - 1, int(round(t_end * self.fps))))

            # Inversion check: if predicted end precedes start, swap them to form a valid interval
            if f_end < f_start:
                f_start, f_end = f_end, f_start

            # Retrieve SeViLA's cross-attention keyframe indices for this question
            sevila_picks = self.sevila_cache.get(cache_key, [])

            # Filter SeViLA frames that fall strictly inside LITA's action window and exclude boundary frames
            inside_lita = [f for f in sevila_picks if f_start <= f <= f_end and 0 < f < total_frames - 1]

            # Calculate how many interior frames are needed (top_k minus the 2 boundary anchors = 3)
            num_interior = top_k - 2

            # Sub-case 1: SeViLA has enough candidate peaks inside LITA's window
            if len(inside_lita) >= num_interior:
                # Downsample/select exactly num_interior frames uniformly from the filtered peaks
                idx_pts = np.round(np.linspace(0, len(inside_lita) - 1, num_interior)).astype(int)
                # Map selected index positions back to actual frame numbers
                interior = [inside_lita[i] for i in idx_pts]

            # Sub-case 2: SeViLA has too few peaks inside the window, but window has positive duration
            elif f_end > f_start:
                # Linearly interpolate interior frames evenly across LITA's predicted action window
                interior = np.linspace(f_start, f_end, num=num_interior, dtype=int).tolist()
                # Ensure interpolated frames remain strictly interior (not 0 or total_frames - 1)
                interior = [f for f in interior if 0 < f < total_frames - 1]

            # Sub-case 3: Degenerate window (f_start == f_end)
            else:
                # Fallback to empty interior to be populated by anchor logic
                interior = []

            # Combine boundary anchors [0, total_frames - 1] with the 3 interior action frames
            combined = sorted(list(set([0] + interior + [total_frames - 1])))

            # Budget guarantee: ensure we have exactly top_k frames if the video has sufficient frames
            while len(combined) < min(top_k, total_frames):
                # Search for the earliest candidate frame not yet included
                for candidate in range(total_frames):
                    if candidate not in combined:
                        # Append the missing candidate frame
                        combined.append(candidate)
                        # Re-sort to maintain strict chronological order
                        combined.sort()
                        break

            # Slice to exactly top_k frames in chronological order
            selected_indices = sorted(combined)[:top_k]

            # Map the selected integer indices to their corresponding file names
            selected_frames = [raw_frames[i] for i in selected_indices]

            # Return the selected filenames, integer indices, and the selection method label
            return selected_frames, selected_indices, "lita_sevila_grounded"

        # ======================================================================
        # BLOCK 5: Tier 2 Fallback - SeViLA Keyframes + Global Boundary Anchors
        # ======================================================================
        # Check if SeViLA keyframes exist even if LITA cache missed
        if cache_key in self.sevila_cache:
            # Extract SeViLA's predicted visual keyframes
            sevila_picks = self.sevila_cache[cache_key]

            # Filter for interior frames excluding index 0 and index total_frames - 1
            interior = [f for f in sevila_picks if 0 < f < total_frames - 1][:top_k - 2]

            # Merge with global video boundary anchors (Frame 0 and Frame N-1)
            combined = sorted(list(set([0] + interior + [total_frames - 1])))

            # Ensure we satisfy the frame budget of top_k
            while len(combined) < min(top_k, total_frames):
                for i in range(total_frames):
                    if i not in combined:
                        combined.append(i)
                        combined.sort()
                        break

            # Slice the final list to exactly top_k indices
            selected_indices = sorted(combined)[:top_k]

            # Map indices to image filenames
            selected_frames = [raw_frames[i] for i in selected_indices]

            # Return results with the SeViLA fallback method identifier
            return selected_frames, selected_indices, "sevila_anchor_fallback"

        # ======================================================================
        # BLOCK 6: Tier 3 Fallback - Uniform Temporal Sampling (MoRA Default)
        # ======================================================================
        # Generate top_k linearly spaced integer frame indices across the entire video
        fallback_indices = np.linspace(0, total_frames - 1, num=top_k, dtype=int).tolist()

        # Map indices to corresponding image file names
        fallback_frames = [raw_frames[i] for i in fallback_indices]

        # Return uniform frames with the uniform fallback method tag
        return fallback_frames, fallback_indices, "uniform_fallback"
