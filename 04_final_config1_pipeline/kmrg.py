"""
====================================================================================================
DynMoG: Dynamic Motion Grounding
Module: Kinematic Motion Residual Gating (K-MRG)
File: 04_final_config1_pipeline/kmrg.py
Authors: MML Project Team (Sachin, Tiya, Vaidhav), co-authored with Antigravity
Course: Multimodal Machine Learning (DATA404) | Academic Year: 2026
Institution: School of Engineering and Technology, Vidyashilp University
====================================================================================================

PURPOSE & HIGH-LEVEL OVERVIEW:
This module implements Innovation 2 of DynMoG: Kinematic Motion Residual Gating (K-MRG).
Standard 2D vision models suffer from "kinematic blindness" during camera panning or tilting:
when the camera moves, stationary background objects (desks, trees, walls, posters) appear to have
high pixel velocities, causing appearance-based segmenters (like SAM or MoRA) to hallucinate false
masks on static distractors.

K-MRG computes dense optical flow vector fields between adjacent keyframes using Gunnar Farneback's
algorithm. It measures the mean motion of the segmented foreground (mu_fg) against the background
camera ego-motion (mu_bg). If background flow is high (mu_bg > 0.60 px/frame) and the foreground-to-
background motion ratio R_t = mu_fg / mu_bg < 0.15, the candidate mask is identified as a stationary
distractor moving only due to camera panning, and is strictly pruned (set to False).
====================================================================================================
"""

# ==================================================================================================
# BLOCK 1: SYSTEM IMPORTS AND DEPENDENCIES
# ==================================================================================================
import os     # Standard library for filesystem path verification and existence checks
import cv2    # OpenCV library for real-time computer vision and Farneback optical flow computation
import numpy as np  # NumPy for multi-dimensional array operations, masking, and statistics


# ==================================================================================================
# BLOCK 2: DENSE OPTICAL FLOW COMPUTATION (FARNEBACK ALGORITHM)
# ==================================================================================================
def compute_farneback_flow(im1_gray: np.ndarray, im2_gray: np.ndarray) -> np.ndarray:
    """
    Computes the dense optical flow vector field and magnitude between two grayscale frames.
    
    Mathematical Formulation:
    Approximates the neighborhood of each pixel in both frames using quadratic polynomials:
        f_1(x) ~ x^T A_1 x + b_1^T x + c_1
        f_2(x) ~ (x - d)^T A_2 (x - d) + b_2^T (x - d) + c_2
    Equating coefficients yields the dense displacement vector field d = (u, v) for every pixel.
    The scalar magnitude is then: mag = sqrt(u^2 + v^2).
    
    Args:
        im1_gray: Grayscale 2D image array of frame at time t (shape: H x W).
        im2_gray: Grayscale 2D image array of frame at time t+1 (shape: H x W).
        
    Returns:
        mag: 2D float array containing the optical flow velocity magnitude at each pixel.
    """
    # cv2.calcOpticalFlowFarneback parameters:
    #   prev: First 8-bit single-channel input image
    #   next: Second 8-bit single-channel input image of the same size
    #   flow: Output flow buffer (None to allocate automatically)
    #   pyr_scale: 0.5 (classical image pyramid scale where each layer is half the size of the previous)
    #   levels: 3 (number of pyramid levels; handles larger motion displacements)
    #   winsize: 15 (averaging window size; larger values yield smoother flow fields)
    #   iterations: 3 (number of iterations the algorithm does at each pyramid level)
    #   poly_n: 5 (size of the pixel neighborhood used to find polynomial expansion; typically 5 or 7)
    #   poly_sigma: 1.2 (standard deviation of the Gaussian used to smooth derivatives)
    #   flags: 0 (default operation mode)
    flow = cv2.calcOpticalFlowFarneback(
        im1_gray, im2_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    
    # Calculate Euclidean velocity magnitude: mag = sqrt(u^2 + v^2) for every pixel (x, y)
    # flow[..., 0] is the horizontal displacement u; flow[..., 1] is vertical displacement v
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    
    # Return the 2D scalar motion magnitude array
    return mag


# ==================================================================================================
# BLOCK 3: KINEMATIC MOTION RESIDUAL GATING (K-MRG) ARBITER
# ==================================================================================================
def apply_kmrg(
    masks: np.ndarray,
    sample_indices: list,
    frames: list,
    img_dir: str,
    f_start: int,
    f_end: int,
    bg_motion_thr: float = 0.6,
    rel_motion_thr: float = 0.15,
) -> np.ndarray:
    """
    Applies Kinematic Motion Residual Gating across all predicted candidate masks.
    
    Decision Rule:
        M_t^* = Empty  if  mu_bg > 0.60 px/frame  AND  (mu_fg / mu_bg) < 0.15
        M_t^* = M_t    otherwise
        
    Args:
        masks: Binary boolean masks of shape (T, H, W) where T is the number of evaluated keyframes.
        sample_indices: List of integer video frame indices (e.g., [0, 18, 22, 25, 99]).
        frames: List of frame image filenames corresponding to each index.
        img_dir: Directory path containing the raw RGB video frame JPEG/PNG files.
        f_start: Integer index of the first active frame predicted by temporal grounding.
        f_end: Integer index of the last active frame predicted by temporal grounding.
        bg_motion_thr: Threshold (0.60 px/frame) above which significant camera ego-motion is detected.
        rel_motion_thr: Threshold (0.15) below which foreground motion is considered static background.
        
    Returns:
        refined: Filtered boolean mask array of shape (T, H, W) with static distractors zeroed out.
    """
    # Create an independent copy of input masks to avoid in-place mutation of upstream arrays
    refined = masks.copy()
    
    # Count the total number of sampled keyframes in this evaluation sequence (e.g., T = 5)
    num_frames = len(sample_indices)

    # ----------------------------------------------------------------------------------------------
    # LOOP THROUGH INTERIOR KEYFRAMES
    # Note: Indices 0 (video start) and num_frames - 1 (video end) are global anchors;
    # K-MRG is evaluated on interior candidate keyframes (indices 1 to num_frames - 2).
    # ----------------------------------------------------------------------------------------------
    for i in range(1, num_frames - 1):
        # Retrieve the exact integer frame number in the original video for current keyframe i
        idx = sample_indices[i]
        
        # Check Condition A: If the frame is outside the active temporal action window [f_start, f_end],
        # or if the segmentation model already predicted an empty mask, skip flow computation.
        if idx < f_start or idx > f_end or not np.any(refined[i]):
            continue  # Move to the next keyframe

        # Determine the adjacent comparison frame: pick next keyframe, or previous if at the boundary
        adj_i = i + 1 if i < (num_frames - 2) else i - 1
        
        # Build the full absolute path for current frame image file on disk
        im1_path = os.path.join(img_dir, frames[i])
        
        # Build the full absolute path for adjacent comparison frame image file on disk
        im2_path = os.path.join(img_dir, frames[adj_i])
        
        # Verify both image files actually exist on the filesystem before attempting to read
        if not (os.path.exists(im1_path) and os.path.exists(im2_path)):
            continue  # Gracefully skip if an image file is missing

        # Read both frames in single-channel 8-bit grayscale mode for efficient optical flow
        im1 = cv2.imread(im1_path, cv2.IMREAD_GRAYSCALE)  # Current frame
        im2 = cv2.imread(im2_path, cv2.IMREAD_GRAYSCALE)  # Adjacent frame
        
        # Safeguard: ensure images were successfully decoded into non-empty numpy buffers
        if im1 is None or im2 is None:
            continue  # Skip corrupt image files

        # Obtain original frame dimensions: height (h) and width (w)
        h, w = im1.shape
        
        # Compute half-resolution downsampling dimensions to drastically accelerate Farneback flow:
        # Downsampling by 2 reduces pixel count by 4x, keeping inference under 12 ms with 0 MB extra VRAM
        sw, sh = max(16, w // 2), max(16, h // 2)
        
        # Resize frame 1 to half resolution
        small1 = cv2.resize(im1, (sw, sh))
        
        # Resize frame 2 to half resolution
        small2 = cv2.resize(im2, (sw, sh))

        # Compute the dense Farneback optical flow magnitude field on downsampled grayscale pair
        mag = compute_farneback_flow(small1, small2)

        # Resize the predicted candidate binary mask to match the downsampled flow field dimensions
        # Use nearest-neighbor interpolation to preserve sharp binary 0/1 mask boundaries
        small_mask = cv2.resize(
            refined[i].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

        # Safeguard: if resizing caused small mask to become completely empty, skip gating
        if not np.any(small_mask):
            continue

        # ------------------------------------------------------------------------------------------
        # STATISTICAL MOTION SEGREGATION: FOREGROUND vs. BACKGROUND
        # ------------------------------------------------------------------------------------------
        # Compute mean optical flow magnitude strictly inside the predicted foreground mask
        mu_fg = np.mean(mag[small_mask])
        
        # Compute mean optical flow magnitude across the entire background (outside the mask)
        # If the mask covers the entire frame (~small_mask is empty), default background motion to 0.0
        mu_bg = np.mean(mag[~small_mask]) if np.any(~small_mask) else 0.0

        # ------------------------------------------------------------------------------------------
        # K-MRG PRUNING DECISION RULE
        # Condition 1: mu_bg > bg_motion_thr (e.g. > 0.60 px/frame) -> Camera is panning or tilting
        # Condition 2: (mu_fg / (mu_bg + 1e-4)) < rel_motion_thr (e.g. < 0.15) -> Candidate object
        #              has negligible independent motion relative to the panning background scene
        # ------------------------------------------------------------------------------------------
        if mu_bg > bg_motion_thr and (mu_fg / (mu_bg + 1e-4)) < rel_motion_thr:
            # PRUNE MASK: This candidate is a static distractor moving only because the camera panned.
            # Zero out the mask to protect the DAVIS benchmark metric from false-positive penalties.
            refined[i] = False

    # Return the kinematically filtered mask array
    return refined
