#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Video Processing & Rendering Utilities for Live Demo
# 
# Purpose:
#   Provides real-time video ingestion, standardized 6.0 FPS temporal resampling,
#   and high-definition video composite rendering with glowing alpha-blended
#   actor masks, contour boundary highlights, and temporal action state banners.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Vision, and Scientific Computing Imports
# ------------------------------------------------------------------------------
# Import os for directory creation and path manipulation
import os

# Import OpenCV for video capture decoding, frame resizing, drawing, and encoding
import cv2

# Import NumPy for array operations and boolean mask manipulation
import numpy as np

# Import typing primitives for clear function signatures
from typing import List, Tuple, Dict, Any


# ------------------------------------------------------------------------------
# BLOCK 2: VideoProcessor Class Definition
# ------------------------------------------------------------------------------
class VideoProcessor:
    """
    Video preprocessing and rendering engine that standardizes arbitrary video
    inputs into 6.0 FPS sequences and produces presentation-quality annotated videos.
    """

    def __init__(self, target_fps: float = 6.0, max_duration_sec: float = 30.0):
        # Target frame rate matching GroundMoRe benchmark standards (6.0 FPS)
        self.target_fps = target_fps

        # Maximum video duration to prevent excessive GPU/CPU processing during live viva
        self.max_duration_sec = max_duration_sec

    # --------------------------------------------------------------------------
    # BLOCK 3: Video Frame Extraction and Standardized Resampling
    # --------------------------------------------------------------------------
    def extract_frames_from_video(
        self,
        video_path: str,
        output_dir: str,
        target_size: Tuple[int, int] = (1280, 720),
    ) -> Tuple[List[str], List[int], float, float]:
        """
        Ingests an arbitrary video file, resamples frames down to target_fps (6.0),
        resizes to standard resolution (1280x720), and saves frames to disk.
        """
        # Create output directory for extracted frame images if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Open video stream using OpenCV VideoCapture
        cap = cv2.VideoCapture(video_path)

        # Check if video was opened successfully
        if not cap.isOpened():
            # Raise an explicit error if video file is corrupted or unsupported
            raise ValueError(f"Could not open video file: {video_path}")

        # Retrieve the native frame rate of the input video
        native_fps = cap.get(cv2.CAP_PROP_FPS)

        # Retrieve total number of raw frames in the video
        total_native_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Fallback to standard 30 FPS if header metadata is missing or invalid
        if native_fps <= 0 or total_native_frames <= 0:
            native_fps = 30.0

        # Calculate native duration of the video in seconds
        native_duration = total_native_frames / native_fps

        # Clamp duration to maximum allowed seconds
        clamped_duration = min(native_duration, self.max_duration_sec)

        # Calculate sampling step interval (e.g. 30 FPS -> 6 FPS => step = 5)
        step = max(1.0, native_fps / self.target_fps)

        # Calculate total target frames to be extracted
        target_frame_count = int(clamped_duration * self.target_fps)

        # Accumulator for saved image filepaths
        frame_paths = []

        # Accumulator for extracted frame integer indices
        frame_indices = []

        # Tracking counter for current native video frame index
        curr_frame_idx = 0

        # Tracking counter for total resampled frames written
        extracted_count = 0

        # Loop through video frames until end of stream or target frame budget reached
        while cap.isOpened() and extracted_count < target_frame_count:
            # Read single video frame from stream
            ret, frame = cap.read()

            # Break if no frame was returned (end of video reached)
            if not ret:
                break

            # Decimation check: only process frames matching the target frame rate cadence
            if int(curr_frame_idx % round(step)) == 0 or step <= 1.0:
                # Get current frame height and width
                h, w = frame.shape[:2]

                # Check if resizing is necessary
                if target_size and (w, h) != target_size:
                    # Calculate aspect-ratio preserving scaling ratio
                    scale = min(target_size[0] / w, target_size[1] / h)

                    # Calculate new scaled width and height
                    nw, nh = int(w * scale), int(h * scale)

                    # Resize frame using area-based interpolation for anti-aliasing
                    frame_resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                else:
                    # Keep original frame if dimensions already match target
                    frame_resized = frame

                # Format frame filename with 6-digit zero padding: frame_000000.png
                frame_name = f"frame_{str(extracted_count).zfill(6)}.png"

                # Build full destination path
                frame_path = os.path.join(output_dir, frame_name)

                # Write frame to disk as lossless PNG
                cv2.imwrite(frame_path, frame_resized)

                # Record filepath in list
                frame_paths.append(frame_path)

                # Record extracted frame index
                frame_indices.append(extracted_count)

                # Increment extracted frame counter
                extracted_count += 1

            # Advance native frame counter
            curr_frame_idx += 1

        # Release video capture resource cleanly
        cap.release()

        # Return extraction summary tuple
        return frame_paths, frame_indices, native_duration, self.target_fps

    # --------------------------------------------------------------------------
    # BLOCK 4: Video Composite Mask Overlay and Annotation Rendering
    # --------------------------------------------------------------------------
    def render_annotated_video(
        self,
        frame_paths: List[str],
        sample_indices: List[int],
        masks: np.ndarray,
        f_start: int,
        f_end: int,
        output_video_path: str,
        fps: float = 6.0,
        color: Tuple[int, int, int] = (0, 255, 128),  # Vibrant Emerald Green (BGR)
        alpha: float = 0.45,
    ) -> str:
        """
        Renders an MP4 video with semi-transparent mask overlays, glowing contours,
        and temporal action interval status tags.
        """
        # Return empty string if no frame paths provided
        if not frame_paths:
            return ""

        # Read first frame to determine video output dimensions
        first_frame = cv2.imread(frame_paths[0])

        # Extract height and width
        h, w = first_frame.shape[:2]

        # Ensure parent directory for output video exists
        os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)

        # Define MP4V codec four-character code
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        # Initialize OpenCV VideoWriter object
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

        # Map each keyframe sample index to its corresponding predicted boolean mask
        mask_map = {}
        for i, idx in enumerate(sample_indices):
            # Verify index is within bounds of available frames and masks
            if idx < len(frame_paths) and i < len(masks):
                # Retrieve mask array
                m = masks[i]

                # Resize mask if dimensions do not match frame size
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

                # Store in dictionary
                mask_map[idx] = m

        # Find keyframe indices that fall inside the active action window [f_start, f_end]
        active_keyframe_indices = [idx for idx in sample_indices if f_start <= idx <= f_end and idx in mask_map]

        # Process each sequential frame in the video
        for frame_idx, f_path in enumerate(frame_paths):
            # Load frame image
            frame = cv2.imread(f_path)

            # Skip if frame image could not be loaded
            if frame is None:
                continue

            # Pointer to active mask for this frame
            current_mask = None

            # Sub-case 1: Frame is one of the explicitly evaluated keyframes
            if frame_idx in mask_map:
                current_mask = mask_map[frame_idx]

            # Sub-case 2: Frame is inside the active action window but between keyframes
            elif f_start <= frame_idx <= f_end and active_keyframe_indices:
                # Interpolate: assign mask from the closest keyframe inside the action window
                nearest_idx = min(active_keyframe_indices, key=lambda x: abs(x - frame_idx))
                current_mask = mask_map[nearest_idx]

            # ------------------------------------------------------------------
            # Sub-Block 4A: Alpha Composite Mask and Draw Glowing Boundary
            # ------------------------------------------------------------------
            # Check if mask is active and contains at least one segmented pixel
            if current_mask is not None and np.any(current_mask):
                # Create duplicate frame buffer for overlay blending
                overlay = frame.copy()

                # Paint target pixels with vibrant green color
                overlay[current_mask] = color

                # Perform alpha blending: 45% overlay + 55% original video frame
                cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

                # Find contour boundaries of the segmented mask region
                contours, _ = cv2.findContours(
                    current_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # Draw outer white glow line (width 2)
                cv2.drawContours(frame, contours, -1, (255, 255, 255), 2)

                # Draw inner vibrant green contour line (width 1)
                cv2.drawContours(frame, contours, -1, color, 1)

            # ------------------------------------------------------------------
            # Sub-Block 4B: Draw Upper-Left Temporal Status Banner
            # ------------------------------------------------------------------
            # Determine if frame is within the grounded action interval
            is_active = (f_start <= frame_idx <= f_end)

            # Format status banner text
            status_text = f"Action Active: Frame {frame_idx}" if is_active else f"Background: Frame {frame_idx}"

            # Green tag for active interval, dark grey tag for background
            tag_color = (0, 200, 100) if is_active else (80, 80, 80)

            # Draw solid dark gray banner background rectangle
            cv2.rectangle(frame, (10, 10), (320, 42), (20, 20, 20), -1)

            # Draw 1-pixel colored border around banner
            cv2.rectangle(frame, (10, 10), (320, 42), tag_color, 1)

            # Render text on banner using anti-aliased Hershey Simplex font
            cv2.putText(
                frame,
                status_text,
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Write composite annotated frame into output video stream
            writer.write(frame)

        # Close video writer and release video file handle
        writer.release()

        # Return file path to rendered video
        return output_video_path
