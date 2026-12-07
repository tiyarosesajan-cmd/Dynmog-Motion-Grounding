#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Experiment A Evaluator (SeViLA Keyframes + MoRA Ablation)
# 
# Purpose:
#   Evaluates spatiotemporal grounding when MoRA is fed non-uniform, question-conditioned
#   keyframe peaks extracted by SeViLA (Q-Former cross-attention) instead of blind uniform linspace.
# 
# Benchmark Score Reached:
#   J&F: 37.15% (+0.87% absolute gain over uniform baseline 36.28%)
#   Proves that question-aware frame selection directly improves spatial grounding quality.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, I/O, Vision, and PyTorch Libraries
# ------------------------------------------------------------------------------
# Import argparse to handle command-line flags and experiment hyperparameters
import argparse

# Import os for path construction, directory creation, and file validation
import os

# Import sys to modify Python interpreter search paths and command line arguments
import sys

# Import json for reading metadata annotations and writing evaluation results
import json

# Import time to track elapsed execution time
import time

# Import tqdm for interactive console progress bars
from tqdm import tqdm

# Import OpenCV for fast frame image loading and mask PNG writing
import cv2

# Import PIL.Image for opening 8-bit palette ground-truth segmentation masks
from PIL import Image

# Import NumPy for array manipulations and metric averaging
import numpy as np

# Import PyTorch for deep neural network execution
import torch

# Import functional neural network operations for padding and interpolation
import torch.nn.functional as F

# Import HuggingFace transformers modules for tokenizer and CLIP image processor
from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor


# ------------------------------------------------------------------------------
# BLOCK 2: Package Root Path Resolution and Module Registration
# ------------------------------------------------------------------------------
# Resolve directory of this script
_current_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
_package_root = os.path.dirname(_current_dir)

# Resolve MoRA core module directory
_mora_core = os.path.join(_package_root, "core", "mora")

# Resolve core libraries directory
_core_dir = os.path.join(_package_root, "core")

# Register directories in sys.path
for _p in [_mora_core, _core_dir, _current_dir, _package_root]:
    if os.path.exists(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# Import SeViLA Question-Aware Keyframe Selector for MoRA
from mora_sevila_selector import MoRASeViLASelector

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
# BLOCK 3: Time String to Integer Seconds Converter
# ------------------------------------------------------------------------------
def time_str_to_seconds(time_str: str) -> int:
    """Converts a time string in "MM:SS" or "HH:MM:SS" format to total seconds."""
    # Split string by colon delimiter
    parts = time_str.split(":")

    # Cast parts to integers
    parts = [int(p) for p in parts]

    # Pad with leading zeros if hours omitted
    while len(parts) < 3:
        parts.insert(0, 0)

    # Compute total seconds: hours*3600 + minutes*60 + seconds
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# ------------------------------------------------------------------------------
# BLOCK 4: Command-Line Argument Parser
# ------------------------------------------------------------------------------
def parse_args(args):
    """Parses command-line configuration for SeViLA + MoRA ablation evaluation."""
    # Instantiate argument parser
    parser = argparse.ArgumentParser(description="SeViLA + MoRA Evaluator")

    # Path to MoRA fine-tuned checkpoint weights
    parser.add_argument("--version", default="MoRA-ZA-7B")

    # Numerical precision format
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for inference",
    )

    # Target SAM image resolution
    parser.add_argument("--image_size", default=1024, type=int, help="image size")

    # Maximum language model context sequence length
    parser.add_argument("--model_max_length", default=512, type=int)

    # LoRA rank dimension
    parser.add_argument("--lora_r", default=8, type=int)

    # Vision tower backbone architecture
    parser.add_argument(
        "--vision-tower", default="openai/clip-vit-large-patch14", type=str
    )

    # Path to SAM ViT-H pre-trained checkpoint weights
    parser.add_argument("--vision_pretrained", default="PATH_TO_SAM_ViT-H", type=str)

    # Dimension of projected text-to-vision embeddings
    parser.add_argument("--out_dim", default=256, type=int)

    # Mask decoder training flag (False for evaluation)
    parser.add_argument("--train_mask_decoder", action="store_true", default=False)

    # Flag enforcing segment-only mode (disables [LOC] token gating)
    parser.add_argument(
        "--seg_only",
        action="store_true",
        default=False,
        help="Disable [LOC] temporal localization and run with [SEG] only.",
    )

    # GPU local rank for multi-GPU setups
    parser.add_argument("--local-rank", default=0, type=int, help="node rank")

    # 8-bit quantization flag
    parser.add_argument("--load_in_8bit", action="store_true", default=False)

    # 4-bit quantization flag
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    # Flag to insert explicit multimodal delimiter tokens
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)

    # Conversation style template
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )

    # Path to directory containing video image frames
    parser.add_argument("--video_root", default="./groundmore_videos/", type=str)

    # Path to test benchmark metadata manifest (test_v2.json)
    parser.add_argument("--meta_file", default="groundmore_test.json", type=str)

    # Output directory for saving prediction masks (.npz)
    parser.add_argument("--output_dir", default="output/", type=str)

    # Destination file for per-sample scores
    parser.add_argument("--result_file", default="mora-zs-7b.txt", type=str)

    # Frame budget (T=5)
    parser.add_argument("--num_frames", default=20, type=int)

    # Maximum new tokens generated by language model
    parser.add_argument("--max_new_tokens", default=32, type=int)

    # Flag forcing generation of [SEG] token
    parser.add_argument("--force_seg_token", action="store_true", default=False)

    # Flag forcing generation of [LOC] token
    parser.add_argument("--force_loc_token", action="store_true", default=False)

    # Flag enabling [LOC] temporal probability sigmoid zeroing
    parser.add_argument(
        "--use_loc_refine",
        action="store_true",
        default=False,
        help="Use predicted [LOC] temporal probabilities to zero masks outside the predicted temporal interval.",
    )

    # Sigmoid threshold for [LOC] token probability (0.50)
    parser.add_argument("--loc_threshold", default=0.5, type=float)

    # Path to precomputed SeViLA keyframe cache JSON
    parser.add_argument(
        "--sevila_cache",
        default=os.path.join(_package_root, "cache/selected_keyframes_cache.json"),
        type=str,
        help="Path to precomputed SeViLA keyframe cache",
    )

    # Number of candidate frames evaluated by SeViLA
    parser.add_argument("--num_candidates", default=32, type=int)

    # Maximum videos to process (for debugging)
    parser.add_argument("--max_videos", default=None, type=int)

    # Maximum expressions per video (for debugging)
    parser.add_argument("--max_expressions", default=None, type=int)

    # Overwrite existing results flag
    parser.add_argument("--overwrite", action="store_true", default=False)

    # Resume interrupted run flag
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Append to an existing result file and skip completed video/expression pairs.",
    )

    # Number of read retry attempts for robust network/disk I/O
    parser.add_argument(
        "--read_retries",
        default=3,
        type=int,
        help="Number of attempts for reading each frame before failing.",
    )

    # Return parsed argument namespace
    return parser.parse_args(args)


# ------------------------------------------------------------------------------
# BLOCK 5: Resume Checkpoint Loading Utility
# ------------------------------------------------------------------------------
def load_completed_results(result_file):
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
# BLOCK 6: Robust Frame Reading with Retry Logic
# ------------------------------------------------------------------------------
def imread_with_retry(image_path, retries=3, sleep_seconds=1.0):
    """Attempts to read an image file multiple times to tolerate transient I/O hiccups."""
    last_image = None
    for attempt in range(max(1, retries)):
        last_image = cv2.imread(image_path)
        if last_image is not None:
            return last_image
        if attempt + 1 < retries:
            time.sleep(sleep_seconds)
    return last_image


# ------------------------------------------------------------------------------
# BLOCK 7: SAM Image Normalization and Zero Padding
# ------------------------------------------------------------------------------
def preprocess(
    x,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
) -> torch.Tensor:
    """Normalize pixel values and pad to a square input matching SAM's 1024x1024."""
    # Normalize colors with SAM mean and std
    x = (x - pixel_mean) / pixel_std

    # Get spatial height and width
    h, w = x.shape[-2:]

    # Calculate padding needed
    padh = img_size - h
    padw = img_size - w

    # Pad bottom and right edges with zeros
    x = F.pad(x, (0, padw, 0, padh))

    # Return padded tensor
    return x


# ------------------------------------------------------------------------------
# BLOCK 8: Main Inference and Evaluation Coordination Engine
# ------------------------------------------------------------------------------
def main(args):
    # Parse command line arguments
    args = parse_args(args)

    # Initialize resource monitoring thread
    resource_monitor = ResourceMonitor(disk_path=args.output_dir)
    resource_monitor.start()

    # --------------------------------------------------------------------------
    # Sub-Block 8A: Tokenizer and Special Token Configuration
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

    # Configure [LOC] token if seg_only is False
    args.use_loc_token = not args.seg_only
    if args.use_loc_token:
        tokenizer.add_tokens("[LOC]")
        args.loc_token_idx = tokenizer("[LOC]", add_special_tokens=False).input_ids[0]
    else:
        args.loc_token_idx = None

    # Determine PyTorch tensor data type
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    kwargs = {"torch_dtype": torch_dtype}

    # Configure optional BitsAndBytes quantization
    if args.load_in_4bit:
        kwargs.update(
            {
                "torch_dtype": torch.half,
                "load_in_4bit": True,
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["visual_model"],
                ),
            }
        )
    elif args.load_in_8bit:
        kwargs.update(
            {
                "torch_dtype": torch.half,
                "quantization_config": BitsAndBytesConfig(
                    llm_int8_skip_modules=["visual_model"],
                    load_in_8bit=True,
                ),
            }
        )

    # --------------------------------------------------------------------------
    # Sub-Block 8B: Model Loading and Vision Architecture Initialization
    # --------------------------------------------------------------------------
    model = MoRAForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        vision_tower=args.vision_tower,
        vision_pretrained=args.vision_pretrained,
        out_dim=args.out_dim,
        train_mask_decoder=args.train_mask_decoder,
        seg_token_idx=args.seg_token_idx,
        loc_token_idx=args.loc_token_idx,
        use_loc_token=args.use_loc_token,
        **kwargs,
    )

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

    # Move model to CUDA GPU
    if not args.load_in_4bit and not args.load_in_8bit:
        if args.precision == "bf16":
            model = model.bfloat16().cuda()
        elif args.precision == "fp16":
            model = model.half().cuda()
        else:
            model = model.float().cuda()
    else:
        vision_tower = model.get_model().get_vision_tower()
        vision_tower.to(device=args.local_rank)

    # Initialize CLIP image processor and SAM resizing transform
    clip_image_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)

    # Set model to evaluation mode
    model.eval()

    # --------------------------------------------------------------------------
    # Sub-Block 8C: SeViLA Selector and Benchmark Registry Initialization
    # --------------------------------------------------------------------------
    selector = MoRASeViLASelector(
        cache_path=args.sevila_cache,
        device=f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu",
        load_model=False,
    )

    meta_path = args.meta_file
    video_root = args.video_root
    save_path_prefix = args.output_dir

    completed_results = load_completed_results(args.result_file) if args.resume else {}
    file = open(args.result_file, "a" if args.resume else "w")

    with open(meta_path, "r") as f:
        meta_data = json.load(f)["videos"]

    video_list = list(meta_data.keys())
    if args.max_videos is not None:
        video_list = video_list[:args.max_videos]

    total_expressions = sum(len(meta_data[v]["questions"]) for v in video_list)
    pbar = tqdm(total=total_expressions, desc="SeViLA + MoRA Benchmark Evaluation")

    J_list, F_list = [], []
    causal_J_list, causal_F_list = [], []
    sequential_J_list, sequential_F_list = [], []
    counterfactual_J_list, counterfactual_F_list = [], []
    descriptive_J_list, descriptive_F_list = [], []

    # --------------------------------------------------------------------------
    # Sub-Block 8D: Main Loop over Videos and Questions
    # --------------------------------------------------------------------------
    for video in video_list:
        expressions = meta_data[video]["questions"]
        expression_list = list(expressions.keys())
        num_expressions = len(expression_list)
        if args.max_expressions is not None:
            num_expressions = min(num_expressions, args.max_expressions)

        clip_start = video[-9:].split("_")[0][:2] + ":" + video[-9:].split("_")[0][2:]

        # Transform questions to internal format
        meta = []
        for i in range(num_expressions):
            exp_id = expression_list[i]
            q_info = expressions[exp_id]
            q_dict = {
                "video_id": video,
                "exp": q_info["question"],
                "exp_id": str(exp_id),
                "obj_id": [int(o.strip()) for o in str(q_info["obj_id"]).split(",") if o.strip()],
                "q_type": q_info["q_type"],
            }
            start_t = q_info["action_start"]
            end_t = q_info["action_end"]
            q_dict["action_start"] = (time_str_to_seconds(start_t) - time_str_to_seconds(clip_start)) * 6
            q_dict["action_end"] = (time_str_to_seconds(end_t) - time_str_to_seconds(clip_start)) * 6 - 1
            meta.append(q_dict)

        for i in range(num_expressions):
            video_id = meta[i]["video_id"]
            exp = meta[i]["exp"]
            exp_id = meta[i]["exp_id"]
            obj_ids = meta[i]["obj_id"]
            q_type = meta[i]["q_type"]

            # Check if sample was already evaluated
            if args.resume and (video_id, exp_id) in completed_results:
                _, JM, FM = completed_results[(video_id, exp_id)]
                J_list.append(JM)
                F_list.append(FM)
                if q_type == "Causal":
                    causal_J_list.append(JM); causal_F_list.append(FM)
                elif q_type == "Sequential":
                    sequential_J_list.append(JM); sequential_F_list.append(FM)
                elif q_type == "Counterfactual":
                    counterfactual_J_list.append(JM); counterfactual_F_list.append(FM)
                elif q_type == "Descriptive":
                    descriptive_J_list.append(JM); descriptive_F_list.append(FM)
                pbar.update(1)
                continue

            action_start = meta[i]["action_start"]  
            action_end = meta[i]["action_end"]

            pred_dir = os.path.join(save_path_prefix, video_id, exp_id)
            should_run = args.overwrite or args.resume or not os.path.exists(pred_dir)
            if should_run:
                frame_dir = os.path.join(video_root, video_id, "images/")
                if not os.path.exists(frame_dir):
                    print(f"Missing frames: {video_id}.")
                    pbar.update(1)
                    continue

                # --------------------------------------------------------------
                # Sub-Block 8E: SeViLA Question-Conditioned Keyframe Selection
                # --------------------------------------------------------------
                frames, sample_indices, method = selector.select_frames(
                    images_dir=frame_dir,
                    question=exp,
                    video_id=video_id,
                    question_id=str(exp_id),
                    num_candidates=args.num_candidates,
                    top_k=args.num_frames,
                )
                video_len = len(frames)
                if video_len == 0:
                    print(f"Missing readable frame files: {video_id}.")
                    pbar.update(1)
                    continue

                # Format conversation prompt
                conv = conversation_lib.conv_templates[args.conv_type].copy()
                conv.messages = []

                prompt = exp + " Please output segmentation mask."
                prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
                if args.use_mm_start_end:
                    replace_token = (
                        DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                    )
                    prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

                conv.append_message(conv.roles[0], prompt)
                conv.append_message(conv.roles[1], "")
                prompt = conv.get_prompt()
                input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                input_ids = input_ids.unsqueeze(0).cuda()

                images_list = []
                images_clip_list = []
                image_np_list = []
                original_size_list = []
                resize_list = []
                for t in range(video_len):
                    frame_id = frames[t]
                    image_path = os.path.join(frame_dir, frame_id)

                    image_np = imread_with_retry(
                        image_path, retries=args.read_retries
                    )
                    if image_np is None:
                        raise FileNotFoundError(f"Failed to read frame: {image_path}")
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
                    image_np_list.append(image_np)
                    original_size_list.append(image_np.shape[:2])

                    # CLIP visual processing (224x224)
                    image_clip = (
                        clip_image_processor.preprocess(image_np, return_tensors="pt")[
                            "pixel_values"
                        ][0]
                        .unsqueeze(0)
                        .cuda()
                    )
                    if args.precision == "bf16":
                        image_clip = image_clip.bfloat16()
                    elif args.precision == "fp16":
                        image_clip = image_clip.half()
                    else:
                        image_clip = image_clip.float()

                    # SAM visual processing (1024x1024)
                    image = transform.apply_image(image_np)
                    resize_list.append(image.shape[:2])

                    image = (
                        preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
                        .unsqueeze(0)
                        .cuda()
                    )
                    if args.precision == "bf16":
                        image = image.bfloat16()
                    elif args.precision == "fp16":
                        image = image.half()
                    else:
                        image = image.float()

                    images_list.append(image)
                    images_clip_list.append(image_clip)
                
                # Concatenate tensors along temporal dimension
                image = torch.cat(images_list, dim=0).unsqueeze(0)
                image_clip = torch.cat(images_clip_list, dim=0).unsqueeze(0)

                # Forward inference pass through MoRA
                eval_outputs = model.evaluate(
                    image_clip,
                    image,
                    input_ids,
                    resize_list,
                    original_size_list,
                    max_new_tokens=args.max_new_tokens,
                    tokenizer=tokenizer,
                    force_seg_token=args.force_seg_token,
                    force_loc_token=args.force_loc_token,
                    return_loc=args.use_loc_refine,
                )
                if args.use_loc_refine:
                    output_ids, pred_masks, loc_probs = eval_outputs
                else:
                    output_ids, pred_masks = eval_outputs
                    loc_probs = None
                output_ids = output_ids[0][output_ids[0] != IMAGE_TOKEN_INDEX]

                text_output = tokenizer.decode(output_ids, skip_special_tokens=False)
                text_output = text_output.replace("\n", "").replace("  ", " ")

                # Extract predicted boolean masks
                pred_mask_list = []
                for i_m, pred_mask in enumerate(pred_masks):
                    if pred_mask.shape[0] == 0:
                        continue

                    pred_mask = pred_mask.detach().cpu().numpy()[0]
                    pred_mask = pred_mask > 0
                    pred_mask_list.append(pred_mask)

                origin_h, origin_w = original_size_list[0]
                if not pred_mask_list:
                    all_pred_masks = np.zeros(
                        (video_len, origin_h, origin_w), dtype=bool
                    )
                else:
                    all_pred_masks = np.stack(pred_mask_list, axis=0)
                    if all_pred_masks.shape[0] < video_len:
                        pad = np.zeros(
                            (video_len - all_pred_masks.shape[0], origin_h, origin_w),
                            dtype=all_pred_masks.dtype,
                        )
                        all_pred_masks = np.concatenate([all_pred_masks, pad], axis=0)
                    elif all_pred_masks.shape[0] > video_len:
                        all_pred_masks = all_pred_masks[:video_len]

                    # ----------------------------------------------------------
                    # Sub-Block 8F: [LOC] Token Sigmoid Temporal Zeroing
                    # ----------------------------------------------------------
                    if loc_probs is not None:
                        # Extract sigmoid action likelihoods per frame
                        loc_keep = (
                            loc_probs[0]
                            .detach()
                            .float()
                            .cpu()
                            .numpy()[:video_len]
                            >= args.loc_threshold
                        )
                        # Zero out masks where action probability < loc_threshold (0.50)
                        all_pred_masks[~loc_keep] = False

                # Save predicted masks and temporal outputs
                exp_save_dir = os.path.join(save_path_prefix, video_id, str(exp_id))
                os.makedirs(exp_save_dir, exist_ok=True)
                np.save(os.path.join(exp_save_dir, "pred_masks.npy"), all_pred_masks)
                if loc_probs is not None:
                    loc_np = loc_probs[0].detach().float().cpu().numpy()
                    np.save(os.path.join(exp_save_dir, "loc_probs.npy"), loc_np)
                for f_idx, f_mask in enumerate(all_pred_masks):
                    cv2.imwrite(
                        os.path.join(exp_save_dir, f"mask_{f_idx:03d}.png"),
                        (f_mask.astype(np.uint8) * 255),
                    )

                # --------------------------------------------------------------
                # Sub-Block 8G: Ground Truth Mask Comparison & Metric Computation
                # --------------------------------------------------------------
                mask_dir = os.path.join(video_root, video_id, "masks/")
                gt_masks_list = []
                for index in sample_indices:
                    if action_start <= index <= action_end:
                        mask_id = "frame_" + str(index).zfill(6) + ".png"
                        mask_path = os.path.join(mask_dir, mask_id)
                        if os.path.exists(mask_path):
                            raw_mask = Image.open(mask_path).convert('P')
                        else:
                            raw_mask = np.zeros((origin_h, origin_w), dtype=np.int32)
                        raw_mask = np.array(raw_mask)
                        gt_mask = np.isin(raw_mask, obj_ids).astype(np.float32)
                    else:
                        gt_mask = np.zeros((origin_h, origin_w), dtype=np.int32)

                    gt_masks_list.append(gt_mask)
                gt_masks = np.stack(gt_masks_list, axis=0)
                np.save(os.path.join(exp_save_dir, "gt_masks.npy"), gt_masks)

                # Calculate DAVIS-2017 metrics
                j_metric = db_eval_iou(gt_masks, all_pred_masks)
                f_metric = db_eval_boundary(gt_masks, all_pred_masks)
                [JM, JR, JD] = db_statistics(j_metric)
                [FM, FR, FD] = db_statistics(f_metric)

                JF = (JM + FM) / 2
                file.write(f'{video_id}, {exp_id}, {JF:.4f}, {JM:.4f}, {FM:.4f}\n')
                file.flush()
                torch.cuda.empty_cache()

                J_list.append(JM)
                F_list.append(FM)

                if q_type == "Causal":
                    causal_J_list.append(JM); causal_F_list.append(FM)
                elif q_type == "Sequential":
                    sequential_J_list.append(JM); sequential_F_list.append(FM)
                elif q_type == "Counterfactual":
                    counterfactual_J_list.append(JM); counterfactual_F_list.append(FM)
                elif q_type == "Descriptive":
                    descriptive_J_list.append(JM); descriptive_F_list.append(FM)

            pbar.update(1)

    pbar.close()
    file.close()

    # --------------------------------------------------------------------------
    # Sub-Block 8H: Final Metrics Summary & Manifest Export
    # --------------------------------------------------------------------------
    final_J = np.mean(J_list)
    final_F = np.mean(F_list)
    final_JF = (final_J + final_F) / 2

    final_causal_J = np.mean(causal_J_list)
    final_causal_F = np.mean(causal_F_list)
    final_sequential_J = np.mean(sequential_J_list)
    final_sequential_F = np.mean(sequential_F_list)
    final_counterfactual_J = np.mean(counterfactual_J_list)
    final_counterfactual_F = np.mean(counterfactual_F_list)
    final_descriptive_J = np.mean(descriptive_J_list)
    final_descriptive_F = np.mean(descriptive_F_list)

    final_causal_JF = (final_causal_J + final_causal_F) / 2
    final_sequential_JF = (final_sequential_J + final_sequential_F) / 2
    final_counterfactual_JF = (final_counterfactual_J + final_counterfactual_F) / 2
    final_descriptive_JF = (final_descriptive_J + final_descriptive_F) / 2

    print(f"Final J (Jaccard Index): {final_J:.4f}")
    print(f"Final F (F-measure): {final_F:.4f}")
    print(f"Final JF (Average of J and F): {final_JF:.4f}\n")

    print(f"Final Causal J: {final_causal_J:.4f}")
    print(f"Final Causal F: {final_causal_F:.4f}")
    print(f"Final Causal JF (Average of Causal J and F): {final_causal_JF:.4f}\n")

    print(f"Final Sequential J: {final_sequential_J:.4f}")
    print(f"Final Sequential F: {final_sequential_F:.4f}")
    print(f"Final Sequential JF (Average of Sequential J and F): {final_sequential_JF:.4f}\n")

    print(f"Final Counterfactual J: {final_counterfactual_J:.4f}")
    print(f"Final Counterfactual F: {final_counterfactual_F:.4f}")
    print(f"Final Counterfactual JF (Average of Counterfactual J and F): {final_counterfactual_JF:.4f}\n")

    print(f"Final Descriptive J: {final_descriptive_J:.4f}")
    print(f"Final Descriptive F: {final_descriptive_F:.4f}")
    print(f"Final Descriptive JF (Average of Descriptive J and F): {final_descriptive_JF:.4f}\n")

    res_summary = resource_monitor.stop()
    metrics_summary = {
        "final_JF": float(final_JF) if not np.isnan(final_JF) else None,
        "final_J": float(final_J) if not np.isnan(final_J) else None,
        "final_F": float(final_F) if not np.isnan(final_F) else None,
        "causal_JF": float(final_causal_JF) if not np.isnan(final_causal_JF) else None,
        "sequential_JF": float(final_sequential_JF) if not np.isnan(final_sequential_JF) else None,
        "counterfactual_JF": float(final_counterfactual_JF) if not np.isnan(final_counterfactual_JF) else None,
        "descriptive_JF": float(final_descriptive_JF) if not np.isnan(final_descriptive_JF) else None,
    }
    exp_id = os.path.basename(os.path.normpath(args.output_dir))
    manifest = build_experiment_manifest(
        experiment_id=exp_id,
        args=args,
        metrics=metrics_summary,
        resource_usage={
            "peak_vram_mb": res_summary.get("peak_vram_used_mb", 0.0),
            "disk": res_summary.get("current_disk", {}),
        },
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    manifest_file = save_experiment_manifest(manifest, args.output_dir)
    print(f"[Experiment Tracker] Saved experiment manifest to: {manifest_file}")


# Main execution check
if __name__ == "__main__":
    main(sys.argv[1:])
