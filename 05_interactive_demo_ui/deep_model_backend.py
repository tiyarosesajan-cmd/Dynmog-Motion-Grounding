#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Deep Model Inference Engine for Interactive UI
# 
# Purpose:
#   Loads MoRA-7B + SAM ViT-H once into GPU VRAM (RTX 4000 Ada, ~16 GB)
#   as a high-performance singleton and performs genuine end-to-end multimodal
#   reasoning segmentation inference on arbitrary user-uploaded video sequences.
# 
# Architecture Details:
#   - Language Model: LLaMA-2 7B fine-tuned with LoRA adapters for video reasoning.
#   - Visual Encoder: CLIP ViT-Large-Patch14 for semantic vision tokens.
#   - Mask Decoder: Segment Anything Model (SAM) ViT-H with custom projection head.
#   - Prompt Special Tokens: [SEG] triggers mask decoder feature generation.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard Libraries and Suppress Runtime Warnings
# ------------------------------------------------------------------------------
# Import os for path construction and environment management
import os

# Import sys to modify Python module search paths
import sys

# Import time to measure GPU inference latency
import time

# Import warnings to suppress non-critical HuggingFace and PyTorch deprecation alerts
import warnings

# Instruct Python warning filter to ignore extraneous warnings during runtime
warnings.filterwarnings("ignore")

# Import OpenCV for high-speed frame loading and colorspace conversions
import cv2

# Import NumPy for numerical matrix operations and mask conversions
import numpy as np

# Import PyTorch for deep neural network execution
import torch

# Import functional neural network operations for padding and interpolation
import torch.nn.functional as F

# Import PIL Image for image format manipulation
from PIL import Image


# ------------------------------------------------------------------------------
# BLOCK 2: Package Root Path Resolution and Core Module Linking
# ------------------------------------------------------------------------------
# Directory where this backend script is stored
app_dir = os.path.dirname(os.path.abspath(__file__))

# Submission package root directory
workspace_root = os.path.dirname(app_dir)

# Path to the MoRA core codebase
mora_root = os.path.join(workspace_root, "core", "mora")

# Fallback path if core/mora is not found directly
if not os.path.exists(mora_root):
    mora_root = os.path.join(workspace_root, "MoRA")

# Add required paths to sys.path in priority order
for p in [workspace_root, mora_root, app_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)


# ------------------------------------------------------------------------------
# BLOCK 3: Model, Tokenizer, and Transformation Imports
# ------------------------------------------------------------------------------
# Import HuggingFace tokenizer and CLIP vision processor
from transformers import AutoTokenizer, CLIPImageProcessor

# Import MoRA Causal Language Model definition containing SAM decoder bindings
from model.MoRA import MoRAForCausalLM

# Import LLaVA conversation template library for structured prompt formatting
from model.llava import conversation as conversation_lib

# Import multimodal tokenizer utility that converts <image> tokens into tensor placeholders
from model.llava.mm_utils import tokenizer_image_token

# Import SAM aspect-ratio preserving resizing utility
from model.segment_anything.utils.transforms import ResizeLongestSide

# Import standard special token identifiers used across LLaVA and MoRA architectures
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX


# ------------------------------------------------------------------------------
# BLOCK 4: Global Singleton Cache Variables
# ------------------------------------------------------------------------------
# Cached MoRA neural network model instance
_MODEL_INSTANCE = None

# Cached HuggingFace AutoTokenizer instance
_TOKENIZER_INSTANCE = None

# Cached CLIP vision preprocessor instance
_CLIP_PROCESSOR = None

# Cached SAM geometric image transformation instance
_SAM_TRANSFORM = None


# ------------------------------------------------------------------------------
# BLOCK 5: Singleton Model Loader with Multi-Alias Prevention
# ------------------------------------------------------------------------------
def get_deep_model():
    """
    Singleton factory function: Loads MoRA-7B and SAM ViT-H weights into GPU VRAM
    only once. Prevents redundant model copies across different Gradio module imports.
    """
    # Declare access to global singleton instance pointers
    global _MODEL_INSTANCE, _TOKENIZER_INSTANCE, _CLIP_PROCESSOR, _SAM_TRANSFORM

    # Return cached instances immediately if already loaded
    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE, _TOKENIZER_INSTANCE, _CLIP_PROCESSOR, _SAM_TRANSFORM

    # Check sys.modules to prevent duplicate loads across relative/absolute import names
    for mod_name in ["deep_model_backend", "demo_ui.deep_model_backend"]:
        if mod_name in sys.modules and getattr(sys.modules[mod_name], "_MODEL_INSTANCE", None) is not None:
            _MODEL_INSTANCE = sys.modules[mod_name]._MODEL_INSTANCE
            _TOKENIZER_INSTANCE = sys.modules[mod_name]._TOKENIZER_INSTANCE
            _CLIP_PROCESSOR = sys.modules[mod_name]._CLIP_PROCESSOR
            _SAM_TRANSFORM = sys.modules[mod_name]._SAM_TRANSFORM
            return _MODEL_INSTANCE, _TOKENIZER_INSTANCE, _CLIP_PROCESSOR, _SAM_TRANSFORM

    # Clear unreferenced PyTorch memory on GPU
    torch.cuda.empty_cache()

    # Path to MoRA fine-tuned checkpoint folder
    version = os.path.join(workspace_root, "checkpoints/mora-ft-lisa7b")
    if not os.path.exists(version):
        version = os.path.join(mora_root, "checkpoints/mora-ft-lisa7b")

    # Path to SAM ViT-H pre-trained checkpoint weights file
    sam_path = os.path.join(workspace_root, "checkpoints/sam_vit_h_4b8939.pth")
    if not os.path.exists(sam_path):
        sam_path = os.path.join(mora_root, "checkpoints/sam_vit_h_4b8939.pth")

    # Notify console that model loading is initiating
    print("[DeepModel] Loading MoRA-7B tokenizer & weights...", flush=True)

    # Initialize tokenizer from pretrained checkpoint
    tokenizer = AutoTokenizer.from_pretrained(
        version,
        model_max_length=512,
        padding_side="right",
        use_fast=False
    )

    # Map pad token to unknown token for padding alignment
    tokenizer.pad_token = tokenizer.unk_token

    # Add the special segmentation trigger token [SEG] to tokenizer vocabulary
    tokenizer.add_tokens("[SEG]")

    # Retrieve integer ID assigned to the new [SEG] token
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    # Instantiate MoRA Causal Language Model
    model = MoRAForCausalLM.from_pretrained(
        version,
        low_cpu_mem_usage=True,
        vision_tower="openai/clip-vit-large-patch14",
        vision_pretrained=sam_path,
        out_dim=256,
        train_mask_decoder=False,
        seg_token_idx=seg_token_idx,
        loc_token_idx=None,
        use_loc_token=False,
        torch_dtype=torch.bfloat16,
    )

    # Configure special token IDs on the model configuration
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # Resize embedding matrices if new tokens expanded vocabulary size
    if len(tokenizer) != model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))

    # Initialize vision modules (CLIP projector and SAM feature adapter)
    model.get_model().initialize_vision_modules(model.get_model().config)

    # Cast vision tower weights to bfloat16 precision
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch.bfloat16)

    # Initialize LISA segmentation head if not present
    if not hasattr(model.get_model(), "visual_model"):
        model.get_model().initialize_lisa_modules(model.get_model().config)

    # Move entire model into GPU VRAM in bfloat16
    model = model.bfloat16().cuda()

    # Set model to evaluation mode (turns off dropout)
    model.eval()

    # Initialize CLIP image processor corresponding to the vision tower
    clip_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)

    # Initialize SAM resizing transformation for 1024x1024 maximum side
    sam_transform = ResizeLongestSide(1024)

    # Store loaded objects in global cache
    _MODEL_INSTANCE = model
    _TOKENIZER_INSTANCE = tokenizer
    _CLIP_PROCESSOR = clip_processor
    _SAM_TRANSFORM = sam_transform

    # Print success confirmation
    print("[DeepModel] MoRA-7B + SAM ViT-H successfully initialized in GPU VRAM!", flush=True)

    # Return loaded references
    return _MODEL_INSTANCE, _TOKENIZER_INSTANCE, _CLIP_PROCESSOR, _SAM_TRANSFORM


# ------------------------------------------------------------------------------
# BLOCK 6: SAM Image Normalization and Zero-Padding
# ------------------------------------------------------------------------------
def preprocess_sam_frame(x: torch.Tensor) -> torch.Tensor:
    """
    Normalizes RGB image tensor with SAM mean/std statistics and pads to 1024x1024.
    """
    # Standard SAM pixel normalization mean values across R, G, B channels
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)

    # Standard SAM pixel normalization standard deviation values
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)

    # Normalize image tensor by subtracting mean and dividing by std
    x = (x - pixel_mean) / pixel_std

    # Extract height and width of resized image
    h, w = x.shape[-2:]

    # Zero-pad right and bottom borders to reach exactly 1024x1024 resolution
    return F.pad(x, (0, 1024 - w, 0, 1024 - h))


# ------------------------------------------------------------------------------
# BLOCK 7: Full MoRA-7B + SAM ViT-H Forward Inference
# ------------------------------------------------------------------------------
def run_mora_sam_inference(frame_paths: list, sample_indices: list, question: str):
    """
    Executes a genuine forward pass through MoRA-7B and SAM ViT-H for 5 frames.
    Returns:
        masks_arr: Boolean NumPy array of shape (5, H, W)
        text_response: Natural language response decoded from the language model
    """
    # Retrieve singleton model instances
    model, tokenizer, clip_processor, sam_transform = get_deep_model()

    # Initialize conversation template for LLaMA-2 instruction format
    conv = conversation_lib.conv_templates["llava_llama_2"].copy()

    # Clear previous messages
    conv.messages = []

    # Clean punctuation from user question
    clean_q = question.strip().rstrip("?")

    # Append request for segmentation mask
    prompt = f"{clean_q}? Please output segmentation mask."

    # Prepend image token placeholder
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt

    # Replace with standard image delimiter tags
    replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    # Append user question to conversation
    conv.append_message(conv.roles[0], prompt)

    # Append empty assistant slot to generate into
    conv.append_message(conv.roles[1], None)

    # Render formatted conversation string
    full_prompt = conv.get_prompt()

    # Tokenize formatted prompt into PyTorch tensor on GPU
    input_ids = tokenizer_image_token(full_prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

    # Lists to store preprocessed tensors for both vision branches
    images_list, images_clip_list, resize_list = [], [], []

    # Default fallback frame dimensions
    origin_h, origin_w = 720, 1280

    # Process each of the 5 selected video frames
    for idx in sample_indices:
        # Load frame image from disk via OpenCV
        img = cv2.imread(frame_paths[idx])

        # Guard against unreadable frames
        if img is None:
            img = np.zeros((origin_h, origin_w, 3), dtype=np.uint8)

        # Convert BGR colorspace to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Record original height and width
        origin_h, origin_w = img.shape[:2]

        # Preprocess frame for CLIP vision tower (224x224)
        clip_val = clip_processor.preprocess(img, return_tensors="pt")["pixel_values"][0].unsqueeze(0).cuda().bfloat16()
        images_clip_list.append(clip_val)

        # Resize longest side to 1024 for SAM encoder
        img_sam = sam_transform.apply_image(img)
        resize_list.append(img_sam.shape[:2])

        # Convert to tensor, normalize, pad to 1024x1024, and cast to bfloat16 on GPU
        sam_tensor = preprocess_sam_frame(
            torch.from_numpy(img_sam).permute(2, 0, 1).contiguous()
        ).unsqueeze(0).cuda().bfloat16()
        images_list.append(sam_tensor)

    # Concatenate SAM frame tensors along temporal dimension: [1, 5, C, 1024, 1024]
    image = torch.cat(images_list, dim=0).unsqueeze(0)

    # Concatenate CLIP frame tensors along temporal dimension: [1, 5, C, 224, 224]
    image_clip = torch.cat(images_clip_list, dim=0).unsqueeze(0)

    # Run inference without gradient computation
    with torch.no_grad():
        output_ids, pred_masks = model.evaluate(
            image_clip,
            image,
            input_ids,
            resize_list,
            [(origin_h, origin_w)],
            max_new_tokens=32,
            tokenizer=tokenizer,
            force_seg_token=False,
            force_loc_token=False,
            return_loc=False,
        )

    # Filter out image placeholder tokens from generated token sequence
    clean_ids = output_ids[0][output_ids[0] != IMAGE_TOKEN_INDEX]

    # Decode tokens to human-readable string
    text_raw = tokenizer.decode(clean_ids, skip_special_tokens=False)

    # Strip instruction markers
    if "[/INST]" in text_raw:
        text_response = text_raw.split("[/INST]")[-1].replace("</s>", "").strip()
    else:
        text_response = text_raw.replace("</s>", "").strip()

    # Process predicted mask tensors into NumPy boolean masks
    masks_numpy = []
    for m in pred_masks:
        if m.shape[0] == 0:
            masks_numpy.append(np.zeros((origin_h, origin_w), dtype=bool))
        else:
            # Threshold SAM logits at 0.0 (sigmoid probability > 0.5)
            m_np = (m.detach().cpu().numpy()[0] > 0).astype(bool)
            masks_numpy.append(m_np)

    # Stack into final 3D NumPy boolean array of shape [5, H, W]
    masks_arr = np.stack(masks_numpy, axis=0)

    # Explicitly deallocate intermediate GPU tensors
    del image, image_clip, input_ids, output_ids, pred_masks
    torch.cuda.empty_cache()

    # Return predictions and generated text
    return masks_arr, text_response
