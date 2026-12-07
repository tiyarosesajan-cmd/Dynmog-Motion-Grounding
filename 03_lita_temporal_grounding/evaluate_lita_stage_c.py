#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Experiment C - MoRA Grounding on LITA Timestamps + SeViLA Keyframes
# 
# Purpose:
#   Executes spatiotemporal reasoning using MoRA-7B + SAM ViT-H on frames
#   grounded jointly by LITA's temporal action window [t_start, t_end] and
#   SeViLA's cross-attention keyframe peaks.
# 
# Key Experimental Configuration:
#   - Segment-Only Mode (--seg_only): [LOC] token disabled to evaluate spatial reasoning.
#   - Frame Budget: T=5 frames (Frame 0, 3 grounded interior frames, Frame N-1).
#   - Precision: bfloat16 for fast forward passes within 16 GB VRAM.
#   - DAVIS Metrics: Evaluates Jaccard (J), Boundary (F), and composite J&F.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Vision, and Deep Learning Framework Imports
# ------------------------------------------------------------------------------
# Import argparse to handle command-line flags and parameters
import argparse

# Import os for path construction and directory operations
import os

# Import sys to modify Python interpreter search paths
import sys

# Import json for parsing dataset manifests and reading precomputed caches
import json

# Import time for measuring inference throughput
import time

# Import tqdm for interactive terminal progress bars
from tqdm import tqdm

# Import OpenCV for fast frame reading and mask visualization
import cv2

# Import PIL.Image for opening and palette conversion of ground truth masks
from PIL import Image

# Import NumPy for array operations and metric calculations
import numpy as np

# Import PyTorch for deep neural network execution
import torch

# Import functional neural network operations for padding and normalization
import torch.nn.functional as F

# Import HuggingFace transformers modules for tokenizer and CLIP image processor
from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor

# Import typing annotations for function signatures
from typing import Dict, Any, Optional, Tuple, List


# ------------------------------------------------------------------------------
# BLOCK 2: Package Root Path Resolution and Core Module Linking
# ------------------------------------------------------------------------------
# Resolve directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
package_root = os.path.dirname(script_dir)

# Resolve workspace root
workspace_root = package_root

# Resolve core modules directory
core_dir = os.path.join(package_root, "core")

# Resolve MoRA core path
mora_core = os.path.join(core_dir, "mora")
mora_root = mora_core

# Add paths to sys.path in priority order
for p in [script_dir, package_root, core_dir, mora_core]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import unified LITA + SeViLA frame selector
from lita_frame_selector import LITAFrameSelector

# Import MoRA Causal Language Model with SAM mask decoder bindings
from model.MoRA import MoRAForCausalLM

# Import LLaVA conversation templates for prompt formatting
from model.llava import conversation as conversation_lib

# Import multimodal tokenizer utility that converts <image> tags into placeholders
from model.llava.mm_utils import tokenizer_image_token

# Import SAM geometric resizing utility preserving aspect ratio
from model.segment_anything.utils.transforms import ResizeLongestSide

# Import standard multimodal token constants
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
)

# Import official DAVIS-2017 IoU and Boundary contour evaluation functions
from davis2017.metrics import db_eval_boundary, db_eval_iou

# Import official DAVIS-2017 statistics aggregator (mean, recall, decay)
from davis2017.utils import db_statistics

# Import hardware resource monitor for VRAM and disk logging
from utils.resource_monitor import ResourceMonitor

# Import experiment tracker for reproducibility manifests
from utils.experiment_tracker import build_experiment_manifest, save_experiment_manifest


# ------------------------------------------------------------------------------
# BLOCK 3: Time Parsing Helper Function
# ------------------------------------------------------------------------------
def time_str_to_seconds(time_str: str) -> int:
    """Converts a timestamp string in "MM:SS" or "HH:MM:SS" format to total seconds."""
    # Split string by colon delimiter
    parts = [int(p) for p in time_str.split(":")]

    # Pad with leading zeros if hours omitted
    while len(parts) < 3:
        parts.insert(0, 0)

    # Return total seconds
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# ------------------------------------------------------------------------------
# BLOCK 4: Command-Line Argument Parser
# ------------------------------------------------------------------------------
def parse_args():
    """Defines and parses command-line parameters for Experiment C evaluation."""
    # Instantiate argument parser
    parser = argparse.ArgumentParser(description="LITA + SeViLA + MoRA GroundMoRe Evaluation")

    # Path to MoRA fine-tuned checkpoint weights
    parser.add_argument("--version", default=os.path.join(package_root, "checkpoints/mora-ft-lisa7b"), type=str)

    # Path to SAM ViT-H pre-trained checkpoint weights
    parser.add_argument("--vision_pretrained", default=os.path.join(package_root, "checkpoints/sam_vit_h_4b8939.pth"), type=str)

    # Numerical precision format
    parser.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])

    # Target SAM image resolution
    parser.add_argument("--image_size", default=1024, type=int)

    # Maximum language model context sequence length
    parser.add_argument("--model_max_length", default=512, type=int)

    # LoRA rank dimension
    parser.add_argument("--lora_r", default=8, type=int)

    # Vision tower backbone architecture
    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14", type=str)

    # Dimension of projected text-to-vision embeddings
    parser.add_argument("--out_dim", default=256, type=int)

    # Mask decoder training flag (False for evaluation)
    parser.add_argument("--train_mask_decoder", action="store_true", default=False)

    # Flag enforcing segment-only mode (disables [LOC] token gating)
    parser.add_argument("--seg_only", action="store_true", default=True)

    # GPU local rank for multi-GPU setups
    parser.add_argument("--local-rank", default=0, type=int)

    # 8-bit quantization flag
    parser.add_argument("--load_in_8bit", action="store_true", default=False)

    # 4-bit quantization flag
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    # Flag to insert explicit multimodal delimiter tokens
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)

    # Conversation style template
    parser.add_argument("--conv_type", default="llava_llama_2", choices=["llava_v1", "llava_llama_2"])

    # Path to directory containing video image frames
    parser.add_argument("--video_root", default=os.path.join(package_root, "../MoRA/groundmore_videos"), type=str)

    # Path to test benchmark metadata manifest (test_v2.json)
    parser.add_argument("--meta_file", default=os.path.join(package_root, "../MoRA/test_v2.json"), type=str)

    # Path to precomputed LITA temporal bounding box cache
    parser.add_argument(
        "--lita_cache",
        default=os.path.join(package_root, "cache/lita_timestamps_cache.json"),
        type=str
    )

    # Path to precomputed SeViLA visual keyframe cache
    parser.add_argument(
        "--sevila_cache",
        default=os.path.join(package_root, "cache/selected_keyframes_cache.json"),
        type=str
    )

    # Output directory for saving prediction masks (.npz)
    parser.add_argument("--output_dir", default=os.path.join(script_dir, "outputs/full_run/"), type=str)

    # Destination file for per-sample scores
    parser.add_argument("--result_file", default=os.path.join(script_dir, "results/lita_scores.txt"), type=str)

    # Destination file for summary text report
    parser.add_argument("--summary_file", default=os.path.join(script_dir, "results/lita_results.txt"), type=str)

    # Destination file for detailed tab-separated scores
    parser.add_argument("--save_scores_path", default=os.path.join(script_dir, "results/lita_scores_detailed.txt"), type=str)

    # Frame budget (T=5)
    parser.add_argument("--num_frames", default=5, type=int)

    # Maximum new tokens generated by language model
    parser.add_argument("--max_new_tokens", default=32, type=int)

    # Flag forcing generation of [SEG] token
    parser.add_argument("--force_seg_token", action="store_true", default=True)

    # Maximum videos to process (for debugging)
    parser.add_argument("--max_videos", default=None, type=int)

    # Maximum expressions per video (for debugging)
    parser.add_argument("--max_expressions", default=None, type=int)

    # Overwrite existing results flag
    parser.add_argument("--overwrite", action="store_true", default=False)

    # Resume interrupted run flag
    parser.add_argument("--resume", action="store_true", default=True)

    # Return parsed arguments
    return parser.parse_args()


# ------------------------------------------------------------------------------
# BLOCK 5: Resume Checkpoint Loading Utility
# ------------------------------------------------------------------------------
def load_completed_results(result_file: str) -> Dict[tuple, tuple]:
    """Reads previously completed question scores from disk to allow resumption."""
    # Initialize dictionary mapping (video, exp_id) -> (JF, J, F)
    completed = {}

    # Return empty dictionary if results file does not exist
    if not os.path.exists(result_file):
        return completed

    # Open and parse scores file
    with open(result_file, "r") as f:
        for line in f:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 5:
                try:
                    completed[(parts[0], parts[1])] = (
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                except ValueError:
                    continue

    # Return parsed completed dictionary
    return completed


# ------------------------------------------------------------------------------
# BLOCK 6: SAM Image Normalization and Zero Padding
# ------------------------------------------------------------------------------
def preprocess(
    x: torch.Tensor,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
) -> torch.Tensor:
    """Normalizes image tensor with SAM statistics and zero-pads to 1024x1024."""
    # Subtract mean and divide by standard deviation
    x = (x - pixel_mean) / pixel_std

    # Get spatial dimensions
    h, w = x.shape[-2:]

    # Calculate padding needed to reach 1024x1024
    padh = img_size - h
    padw = img_size - w

    # Pad bottom and right edges with zeros
    x = F.pad(x, (0, padw, 0, padh))

    # Return preprocessed tensor
    return x


# ------------------------------------------------------------------------------
# BLOCK 7: Main Evaluation Execution Engine
# ------------------------------------------------------------------------------
def main():
    # Parse input arguments
    args = parse_args()

    # Ensure output directories exist
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.result_file)), exist_ok=True)

    # Initialize resource monitoring thread
    resource_monitor = ResourceMonitor(disk_path=args.output_dir)
    resource_monitor.start()

    # Log execution announcement banner
    print("=" * 80)
    print("STAGE 3: MORA SPATIAL SEGMENTATION (LITA TIMESTAMPS + SEVILA PEAKS)")
    print(f"MoRA Model   : {args.version}")
    print(f"LITA Cache   : {args.lita_cache}")
    print(f"SeViLA Cache : {args.sevila_cache}")
    print(f"Scores File  : {args.result_file}")
    print(f"Mode         : [SEG]-Only (LOC token disabled)")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # Sub-Block 7A: Tokenizer and Special Token Configuration
    # --------------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # Map pad token to unknown token
    tokenizer.pad_token = tokenizer.unk_token

    # Add [SEG] token to vocabulary
    tokenizer.add_tokens("[SEG]")

    # Extract ID of [SEG] token
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    # Explicitly disable [LOC] localization token in Experiment C
    args.use_loc_token = False
    args.loc_token_idx = None

    # Determine PyTorch tensor data type
    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    kwargs = {"torch_dtype": torch_dtype}

    # --------------------------------------------------------------------------
    # Sub-Block 7B: Model Loading and Vision Module Initialization
    # --------------------------------------------------------------------------
    print("[MoRA] Loading model with low_cpu_mem_usage=True...")
    model = MoRAForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        vision_tower=args.vision_tower,
        vision_pretrained=args.vision_pretrained,
        out_dim=args.out_dim,
        train_mask_decoder=args.train_mask_decoder,
        seg_token_idx=args.seg_token_idx,
        loc_token_idx=None,
        use_loc_token=False,
        **kwargs,
    )
    model.use_loc_token = False
    model.loc_token_idx = None

    # Align token IDs
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # Resize embedding matrices if necessary
    if len(tokenizer) != model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))

    # Initialize CLIP vision tower and SAM adapter layers
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype)

    # Initialize LISA modules if not already present
    if not hasattr(model.get_model(), "visual_model"):
        model.get_model().initialize_lisa_modules(model.get_model().config)

    # Move model to CUDA GPU in bfloat16
    model = model.bfloat16().cuda()
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(device=args.local_rank)

    # Initialize CLIP image processor and SAM resizing transform
    clip_image_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)

    # Set model to evaluation mode
    model.eval()

    # --------------------------------------------------------------------------
    # Sub-Block 7C: Benchmark Dataset and Metric Accumulator Setup
    # --------------------------------------------------------------------------
    J_list, F_list = [], []
    causal_J_list, causal_F_list = [], []
    sequential_J_list, sequential_F_list = [], []
    counterfactual_J_list, counterfactual_F_list = [], []
    descriptive_J_list, descriptive_F_list = [], []

    # Instantiate hybrid LITA + SeViLA frame selector
    selector = LITAFrameSelector(
        lita_cache_path=args.lita_cache,
        sevila_cache_path=args.sevila_cache
    )

    # Load existing results for resumption
    completed_results = load_completed_results(args.result_file) if args.resume else {}

    # Open scores file in append or write mode
    res_file = open(args.result_file, "a" if args.resume else "w")

    # Load test metadata manifest
    with open(args.meta_file, "r") as f:
        metadata = json.load(f)["videos"]

    # Extract video keys
    video_list = list(metadata.keys())
    if args.max_videos is not None:
        video_list = video_list[:args.max_videos]

    # Calculate total questions
    total_expressions = sum(len(metadata[v]["questions"]) for v in video_list)

    # Initialize progress bar
    pbar = tqdm(total=total_expressions, desc="LITA GroundMoRe Evaluation")

    # --------------------------------------------------------------------------
    # Sub-Block 7D: Main Evaluation Loop over Videos and Questions
    # --------------------------------------------------------------------------
    for video in video_list:
        expressions = metadata[video]["questions"]
        expression_list = list(expressions.keys())
        num_expressions = len(expression_list)
        if args.max_expressions is not None:
            num_expressions = min(num_expressions, args.max_expressions)

        # Parse clip start timestamp
        clip_start = video[-9:].split("_")[0][:2] + ":" + video[-9:].split("_")[0][2:]

        for i in range(num_expressions):
            exp_id = expression_list[i]
            q_info = expressions[exp_id]
            exp = q_info["question"]
            q_type = q_info["q_type"]
            obj_ids = [int(o.strip()) for o in str(q_info["obj_id"]).split(",") if o.strip()]

            # Ground truth action window bounds
            start_t = q_info["action_start"]
            end_t = q_info["action_end"]
            action_start = (time_str_to_seconds(start_t) - time_str_to_seconds(clip_start)) * 6
            action_end = (time_str_to_seconds(end_t) - time_str_to_seconds(clip_start)) * 6 - 1

            # Check if sample was already evaluated
            if args.resume and (video, exp_id) in completed_results:
                _, JM, FM = completed_results[(video, exp_id)]
                J_list.append(JM); F_list.append(FM)
                if q_type == "Causal": causal_J_list.append(JM); causal_F_list.append(FM)
                elif q_type == "Sequential": sequential_J_list.append(JM); sequential_F_list.append(FM)
                elif q_type == "Counterfactual": counterfactual_J_list.append(JM); counterfactual_F_list.append(FM)
                elif q_type == "Descriptive": descriptive_J_list.append(JM); descriptive_F_list.append(FM)
                pbar.update(1)
                continue

            frame_dir = os.path.join(args.video_root, video, "images/")
            if not os.path.isdir(frame_dir):
                pbar.update(1)
                continue

            # Select 5 frames via LITA + SeViLA hybrid selector
            frames, sample_indices, method = selector.select_frames(
                images_dir=frame_dir,
                question=exp,
                video_id=video,
                question_id=str(exp_id),
                top_k=args.num_frames
            )
            video_len = len(frames)
            if video_len == 0:
                pbar.update(1)
                continue

            # Format conversation prompt
            conv = conversation_lib.conv_templates[args.conv_type].copy()
            conv.messages = []
            prompt = exp + " Please output segmentation mask."
            prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
            if args.use_mm_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            # Preprocess the 5 selected frames
            images_list = []
            images_clip_list = []
            resize_list = []
            valid_frames = True
            for frame_name in frames:
                img_path = os.path.join(frame_dir, frame_name)
                image_np = cv2.imread(img_path)
                if image_np is None:
                    valid_frames = False; break
                image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
                origin_h, origin_w = image_np.shape[:2]

                # CLIP visual processing (224x224)
                image_clip = clip_image_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0].unsqueeze(0).cuda().bfloat16()

                # SAM visual processing (1024x1024)
                image = transform.apply_image(image_np)
                resize_list.append(image.shape[:2])
                image = preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous()).unsqueeze(0).cuda().bfloat16()

                images_list.append(image)
                images_clip_list.append(image_clip)

            if not valid_frames or not images_list:
                pbar.update(1)
                continue

            # Concatenate tensors along temporal dimension
            image = torch.cat(images_list, dim=0).unsqueeze(0)
            image_clip = torch.cat(images_clip_list, dim=0).unsqueeze(0)
            input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

            # Execute forward inference pass
            with torch.no_grad():
                eval_outputs = model.evaluate(
                    image_clip, image, input_ids, resize_list, [(origin_h, origin_w)],
                    max_new_tokens=args.max_new_tokens, tokenizer=tokenizer,
                    force_seg_token=args.force_seg_token, force_loc_token=False, return_loc=False
                )

            output_ids, pred_masks = eval_outputs

            # Extract predicted boolean masks
            pred_mask_list = []
            for pred_mask in pred_masks:
                if pred_mask.shape[0] == 0: continue
                pred_mask = pred_mask.detach().cpu().numpy()[0] > 0
                pred_mask_list.append(pred_mask)

            # Pad or slice mask stack
            if not pred_mask_list:
                all_pred_masks = np.zeros((video_len, origin_h, origin_w), dtype=bool)
            else:
                all_pred_masks = np.stack(pred_mask_list, axis=0)
                if all_pred_masks.shape[0] < video_len:
                    pad = np.zeros((video_len - all_pred_masks.shape[0], origin_h, origin_w), dtype=all_pred_masks.dtype)
                    all_pred_masks = np.concatenate([all_pred_masks, pad], axis=0)
                elif all_pred_masks.shape[0] > video_len:
                    all_pred_masks = all_pred_masks[:video_len]

            # Save lightweight compressed NPZ prediction masks to disk
            exp_save_dir = os.path.join(args.output_dir, video, str(exp_id))
            os.makedirs(exp_save_dir, exist_ok=True)
            np.savez_compressed(os.path.join(exp_save_dir, "pred_masks.npz"), pred_masks=all_pred_masks.astype(bool))

            # Save visual mask PNGs
            for f_idx, f_mask in enumerate(all_pred_masks):
                cv2.imwrite(os.path.join(exp_save_dir, f"mask_{f_idx:03d}.png"), (f_mask.astype(np.uint8) * 255))

            # ------------------------------------------------------------------
            # Sub-Block 7E: Ground Truth Mask Comparison & Metric Computation
            # ------------------------------------------------------------------
            mask_dir = os.path.join(args.video_root, video, "masks/")
            gt_masks_list = []
            for index in sample_indices:
                if action_start <= index <= action_end:
                    mask_path = os.path.join(mask_dir, f"frame_{str(index).zfill(6)}.png")
                    if os.path.exists(mask_path):
                        raw_mask = np.array(Image.open(mask_path).convert('P'))
                        gt_mask = np.isin(raw_mask, obj_ids).astype(np.float32)
                    else:
                        gt_mask = np.zeros((origin_h, origin_w), dtype=np.int32)
                else:
                    gt_mask = np.zeros((origin_h, origin_w), dtype=np.int32)
                gt_masks_list.append(gt_mask)
            gt_masks = np.stack(gt_masks_list, axis=0)

            # Evaluate DAVIS-2017 metrics
            j_metric = db_eval_iou(gt_masks, all_pred_masks)
            f_metric = db_eval_boundary(gt_masks, all_pred_masks)
            [JM, JR, JD] = db_statistics(j_metric)
            [FM, FR, FD] = db_statistics(f_metric)
            JF = (JM + FM) / 2

            # Write results line to disk
            res_file.write(f"{video}, {exp_id}, {JF:.4f}, {JM:.4f}, {FM:.4f}\n")
            res_file.flush()

            # Write detailed diagnostics if enabled
            if args.save_scores_path:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_scores_path)), exist_ok=True)
                with open(args.save_scores_path, "a") as f_det:
                    f_det.write(f"{video}\t{exp_id}\t{q_type}\t{method}\t{JM:.4f}\t{FM:.4f}\t{JF:.4f}\n")

            # Clear CUDA cache
            torch.cuda.empty_cache()

            # Record scores for aggregation
            J_list.append(JM); F_list.append(FM)
            if q_type == "Causal": causal_J_list.append(JM); causal_F_list.append(FM)
            elif q_type == "Sequential": sequential_J_list.append(JM); sequential_F_list.append(FM)
            elif q_type == "Counterfactual": counterfactual_J_list.append(JM); counterfactual_F_list.append(FM)
            elif q_type == "Descriptive": descriptive_J_list.append(JM); descriptive_F_list.append(FM)
            pbar.update(1)

    # Close progress bar and file handles
    pbar.close()
    res_file.close()

    # --------------------------------------------------------------------------
    # Sub-Block 7F: Summary Aggregation and Manifest Export
    # --------------------------------------------------------------------------
    final_J = float(np.mean(J_list)) if J_list else 0.0
    final_F = float(np.mean(F_list)) if F_list else 0.0
    final_JF = (final_J + final_F) / 2
    final_causal_JF = (float(np.mean(causal_J_list)) + float(np.mean(causal_F_list))) / 2 if causal_J_list else 0.0
    final_sequential_JF = (float(np.mean(sequential_J_list)) + float(np.mean(sequential_F_list))) / 2 if sequential_J_list else 0.0
    final_counterfactual_JF = (float(np.mean(counterfactual_J_list)) + float(np.mean(counterfactual_F_list))) / 2 if counterfactual_J_list else 0.0
    final_descriptive_JF = (float(np.mean(descriptive_J_list)) + float(np.mean(descriptive_F_list))) / 2 if descriptive_J_list else 0.0

    # Build summary text banner
    summary_text = (
        "===========================================================================\n"
        "SEVILA + LITA + MORA GROUNDMORE EVALUATION RESULTS (Experiment C)\n"
        "===========================================================================\n"
        f"Overall J&F (Average)       : {final_JF:.4f}\n"
        f"Overall J (Jaccard Index)   : {final_J:.4f}\n"
        f"Overall F (F-measure)       : {final_F:.4f}\n"
        "---------------------------------------------------------------------------\n"
        f"Causal J&F                  : {final_causal_JF:.4f}\n"
        f"Sequential J&F              : {final_sequential_JF:.4f}\n"
        f"Counterfactual J&F          : {final_counterfactual_JF:.4f}\n"
        f"Descriptive J&F             : {final_descriptive_JF:.4f}\n"
        "===========================================================================\n"
    )
    print("\n" + summary_text)

    # Save summary report
    with open(args.summary_file, "w") as f_sum:
        f_sum.write(summary_text)

    # Stop resource monitoring and save manifest
    res_summary = resource_monitor.stop()
    manifest = build_experiment_manifest(
        experiment_id="sevila_lita_mora",
        args=args,
        metrics={"final_JF": final_JF, "final_J": final_J, "final_F": final_F},
        resource_usage={"peak_vram_mb": res_summary.get("peak_vram_used_mb", 0.0)},
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    save_experiment_manifest(manifest, args.output_dir)


# Standard main block
if __name__ == "__main__":
    main()
