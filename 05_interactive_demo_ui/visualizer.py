#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Visualization and Diagnostic Card Generators for Live Demo UI
# 
# Purpose:
#   Renders rich visual artifacts and diagnostic UI components:
#     1. Interactive HTML macro-temporal timeline showing the action span.
#     2. 5-frame discrete filmstrip gallery with green mask overlays and status.
#     3. Real-time markdown callout cards for K-MRG kinematic optical flow verification.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Vision, and Typing Imports
# ------------------------------------------------------------------------------
# Import os for filesystem path handling
import os

# Import OpenCV for image reading, color transforms, alpha blending, and contour drawing
import cv2

# Import NumPy for array manipulation and boolean logic
import numpy as np

# Import PIL.Image to format rendered RGB arrays into Gradio Gallery compatible objects
from PIL import Image

# Import typing primitives for clear function signatures
from typing import List, Tuple, Dict, Any


# ------------------------------------------------------------------------------
# BLOCK 2: DemoVisualizer Class Definition
# ------------------------------------------------------------------------------
class DemoVisualizer:
    """
    Diagnostic visualizer class that formats segmentation results into web-ready
    HTML components, annotated image galleries, and informative markdown cards.
    """

    # --------------------------------------------------------------------------
    # BLOCK 3: HTML Macro-Temporal Timeline Generator
    # --------------------------------------------------------------------------
    @staticmethod
    def generate_timeline_html(
        total_duration_sec: float,   # Total video length in seconds
        start_sec: float,            # Localized action start time in seconds
        end_sec: float,              # Localized action end time in seconds
        used_fallback: bool,         # Whether Action Span Fallback prior was triggered
    ) -> str:
        """
        Generates responsive HTML markup representing a continuous timeline bar
        highlighting the grounded action span with color-coded provenance badges.
        """
        # Ensure action duration is non-negative and at least 0.1s
        dur = max(0.1, end_sec - start_sec)

        # Calculate left percentage offset on the timeline bar: (t_start / total) * 100
        left_pct = min(100.0, max(0.0, (start_sec / max(0.1, total_duration_sec)) * 100))

        # Calculate width percentage of the action window: (dur / total) * 100
        width_pct = min(100.0 - left_pct, max(2.0, (dur / max(0.1, total_duration_sec)) * 100))

        # Determine provenance badge: Green for Fallback Prior, Blue for LITA Natural Window
        mode_badge = (
            "<span style='background: #10B981; color: white; padding: 2px 8px; border-radius: 4px; font-weight: bold;'>Visual Span Prior Fallback (Rescued)</span>"
            if used_fallback
            else "<span style='background: #3B82F6; color: white; padding: 2px 8px; border-radius: 4px; font-weight: bold;'>LITA Natural Action Window</span>"
        )

        # Construct styled HTML block with CSS gradients and flexbox alignment
        html = f"""
        <div style="background: #1E293B; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px; color: #F8FAFC; border: 1px solid #334155; font-family: sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 600; font-size: 15px;">Temporal Action Window: <span style="color: #38BDF8;">{start_sec:.2f}s - {end_sec:.2f}s</span> (Duration: {dur:.2f}s / {total_duration_sec:.1f}s)</span>
                <div>{mode_badge}</div>
            </div>
            <div style="position: relative; width: 100%; height: 20px; background: #0F172A; border-radius: 10px; overflow: hidden; border: 1px solid #475569;">
                <div style="position: absolute; left: {left_pct:.1f}%; width: {width_pct:.1f}%; height: 100%; background: linear-gradient(90deg, #10B981, #06B6D4); border-radius: 6px; box-shadow: 0 0 10px rgba(16, 185, 129, 0.6);"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; color: #94A3B8; margin-top: 4px;">
                <span>0.0s (Start)</span>
                <span>Video Duration: {total_duration_sec:.1f}s</span>
            </div>
        </div>
        """
        # Return generated HTML string
        return html

    # --------------------------------------------------------------------------
    # BLOCK 4: Discrete 5-Keyframe Filmstrip Gallery Generator
    # --------------------------------------------------------------------------
    @staticmethod
    def generate_filmstrip(
        frame_paths: List[str],      # All video frame paths
        sample_indices: List[int],   # 5 selected frame indices [0, kf1, kf2, kf3, N-1]
        masks: np.ndarray,           # Predicted boolean masks array [5, H, W]
        f_start: int,                # Start frame index of action window
        f_end: int,                  # End frame index of action window
        fps: float = 6.0,            # Frame rate of video
    ) -> List[Tuple[Image.Image, str]]:
        """
        Formats each of the 5 sampled keyframes with glowing green mask overlays,
        timestamp tags, and pipeline status captions for the Gradio Gallery widget.
        """
        # Initialize list to hold tuples of (PIL Image, caption string)
        gallery_items = []

        # Standard semantic labels corresponding to the 5-frame budget
        labels = [
            "Anchor 0 (Video Start)",
            "Keyframe 1 (SeViLA Focus)",
            "Keyframe 2 (SeViLA Focus)",
            "Keyframe 3 (SeViLA Focus)",
            "Anchor 4 (Video End)",
        ]

        # Iterate over each of the 5 sampled frames
        for i, idx in enumerate(sample_indices):
            # Guard against invalid frame index or mask index out of range
            if idx >= len(frame_paths) or i >= len(masks):
                continue

            # Load frame image from disk
            frame = cv2.imread(frame_paths[idx])

            # Skip if frame image failed to load
            if frame is None:
                continue

            # Get frame dimensions
            h, w = frame.shape[:2]

            # Extract corresponding boolean prediction mask
            mask = masks[i]

            # Resize mask to match frame dimensions if necessary
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

            # Check if frame index falls within the active action interval
            is_inside_action = (f_start <= idx <= f_end)

            # Check if the mask contains any positive segmented pixels
            has_mask = np.any(mask)

            # Apply semi-transparent emerald green overlay if mask is non-empty
            if has_mask:
                # Copy frame for blending
                overlay = frame.copy()

                # Paint segmented pixels green (BGR: 0, 255, 128)
                overlay[mask] = (0, 255, 128)

                # Alpha blend: 45% mask color + 55% original scene
                cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

                # Extract outer contour boundaries
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # Draw outer white glow line (thickness 2)
                cv2.drawContours(frame, contours, -1, (255, 255, 255), 2)

                # Draw inner green contour line (thickness 1)
                cv2.drawContours(frame, contours, -1, (0, 255, 128), 1)

            # Calculate continuous timestamp in seconds
            timestamp_sec = idx / fps

            # Draw dark background badge for timestamp text
            cv2.rectangle(frame, (10, 10), (220, 36), (15, 23, 42), -1)

            # Draw white timestamp text
            cv2.putText(
                frame,
                f"t = {timestamp_sec:.2f}s (Frame {idx})",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Convert OpenCV BGR format to RGB for PIL Image compatibility
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert NumPy array to PIL Image
            pil_img = Image.fromarray(frame_rgb)

            # Determine human-readable status badge string
            status_str = "ACTIVE MASK" if (has_mask and is_inside_action) else ("ZEROED OUT" if not is_inside_action else "EMPTY")

            # Construct composite caption string
            caption = f"{labels[min(i, len(labels)-1)]} | {status_str}"

            # Append (Image, caption) tuple to gallery output list
            gallery_items.append((pil_img, caption))

        # Return list of gallery items
        return gallery_items

    # --------------------------------------------------------------------------
    # BLOCK 5: K-MRG Kinematic Optical Flow Diagnostic Card
    # --------------------------------------------------------------------------
    @staticmethod
    def generate_kmrg_status_markdown(
        gated_frames_count: int,         # Number of frames zeroed out by K-MRG
        interior_keyframe_count: int = 3, # Total evaluated interior frames
    ) -> str:
        """
        Formats a GitHub-style alert callout card reporting optical flow motion
        verification status and false-positive suppression statistics.
        """
        # If one or more static distractor masks were filtered out:
        if gated_frames_count > 0:
            return (
                f"> [!TIP]\n"
                f"> **K-MRG Status**: **Active Filtering Applied**\n"
                f"> Dense Farnebäck optical flow detected high background camera motion ($\\mu_{{bg}} > 0.60$ px/frame) "
                f"and successfully suppressed **{gated_frames_count} static distractor mask(s)** from contaminating the evaluation."
            )
        # If all masks exhibited genuine kinematic movement:
        else:
            return (
                f"> [!NOTE]\n"
                f"> **K-MRG Status**: **Motion Verified**\n"
                f"> All active interior masks exhibited genuine kinematic movement relative to background scene flow. Zero spurious clutter detected."
            )
