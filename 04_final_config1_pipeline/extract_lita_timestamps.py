#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Stage 1 - LITA Temporal Action Localizer (RTL Extractor)
# 
# Purpose:
#   Executes Reasoning Temporal Localization (RTL) using LITA-Vicuna-13B.
#   Given a raw video clip and a complex multi-step reasoning question, LITA
#   predicts the exact temporal start and end boundaries [t_start, t_end] in seconds.
# 
# Key Technical Features:
#   - 4-bit BitsAndBytes Quantization to operate within ~8.5 GB VRAM budget.
#   - Transformers monkey-patch for device dispatch and Rotary Position Embeddings.
#   - Time-token decoding: translates discrete vocab tokens <time_k> to continuous seconds.
#   - Incremental progress saving to avoid losing inference progress.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Regular Expressions, and Machine Learning Imports
# ------------------------------------------------------------------------------
# Import os for directory checks, path manipulation, and environment setup
import os

# Import sys for system path modification and command line exit controls
import sys

# Import json for serializing and deserializing timestamp cache files
import json

# Import re (regular expressions) to parse timestamp tags like "<2.45>" from model output
import re

# Import argparse to parse command-line configurations and runtime flags
import argparse

# Import tqdm to render an interactive progress bar in the terminal
from tqdm import tqdm

# Import PyTorch for tensor manipulation and GPU memory operations
import torch

# Import HuggingFace base model class to monkey-patch device transfer methods
from transformers.modeling_utils import PreTrainedModel

# Import internal LLaMA modeling module to patch rotary embedding buffer devices
import transformers.models.llama.modeling_llama as llama_mod


# ------------------------------------------------------------------------------
# BLOCK 2: Monkey-Patches for 4-bit BitsAndBytes Quantization Compatibility
# ------------------------------------------------------------------------------
# Fix 1: Older transformers PreTrainedModel.to raises ValueError on 4-bit models
# when accelerate dispatch_model calls model.to(device). We make it a safe no-op.
orig_to = PreTrainedModel.to
def safe_to(self, *args, **kwargs):
    # Check if the model has already been quantized via BitsAndBytes
    if getattr(self, "is_quantized", False):
        # Return self without attempting re-allocation to prevent PyTorch exception
        return self
    # Otherwise call the original PyTorch model.to() method
    return orig_to(self, *args, **kwargs)
# Override the PreTrainedModel.to method globally with our safe implementation
PreTrainedModel.to = safe_to

# Fix 2: Rotary embedding buffers (cos_cached, sin_cached) remain on CPU unless
# explicitly matched to input device during the forward pass.
orig_rotary_forward = llama_mod.LlamaRotaryEmbedding.forward
def patched_rotary_forward(self, x, seq_len=None):
    # If the requested sequence length exceeds cached limit or device mismatch occurs:
    if seq_len > self.max_seq_len_cached or self.cos_cached.device != x.device:
        # Re-initialize cosine and sine cache buffers directly on the GPU device
        self._set_cos_sin_cache(seq_len=max(seq_len, self.max_seq_len_cached), device=x.device, dtype=x.dtype)
    # Return device-aligned sliced cosine and sine embeddings
    return (
        self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype, device=x.device),
        self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype, device=x.device),
    )
# Apply the patched forward pass to LlamaRotaryEmbedding
llama_mod.LlamaRotaryEmbedding.forward = patched_rotary_forward


# ------------------------------------------------------------------------------
# BLOCK 3: Path Resolution - Link to core/lita and core/llava
# ------------------------------------------------------------------------------
# Get current directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
pkg_root = os.path.abspath(os.path.join(script_dir, ".."))

# Resolve core modules directory
core_dir = os.path.join(pkg_root, "core")

# Register directories in sys.path if not already present
for p in [pkg_root, core_dir, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import LITA architectural constants and special token templates
from lita.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, TIME_TOKEN_TEMPLATE

# Import LITA model loader supporting 4-bit quantization and LoRA adapters
from lita.model.builder import load_pretrained_model

# Import video frame preprocessor function
from lita.utils import load_video_frames

# Import LLaVA conversation templates for prompt formatting
from llava.conversation import conv_templates

# Import tokenizer utility that maps <image> tags into multimodal tensor placeholders
from llava.mm_utils import tokenizer_image_token


# ------------------------------------------------------------------------------
# BLOCK 4: Command Line Argument Parsing
# ------------------------------------------------------------------------------
def parse_args():
    """Defines and parses user-configurable arguments for LITA RTL extraction."""
    # Initialize argument parser
    parser = argparse.ArgumentParser(description="Extract LITA Action Timestamps")

    # Path to downloaded or fine-tuned LITA checkpoint weights
    parser.add_argument(
        "--model_path",
        default=os.path.join(pkg_root, "checkpoints/lita-vicuna-v1-3-13b"),
        type=str,
        help="Path to LITA checkpoint"
    )

    # Path to dataset ground truth and question annotations JSON
    parser.add_argument(
        "--meta_file",
        required=True,
        type=str,
        help="Path to benchmark metadata JSON (e.g. test_v2.json)"
    )

    # Path to root folder containing video directories
    parser.add_argument(
        "--video_root",
        required=True,
        type=str,
        help="Path to video images directory"
    )

    # Target path where extracted timestamp JSON will be written
    parser.add_argument(
        "--output_cache",
        default=os.path.join(pkg_root, "cache/lita_timestamps_cache.json"),
        type=str
    )

    # Flag to enable 4-bit BitsAndBytes quantization (crucial for consumer GPUs)
    parser.add_argument("--load_4bit", action="store_true", default=True, help="Run in 4-bit for 8.5 GB VRAM")

    # Conversation style template (llava_v1 for Vicuna-based models)
    parser.add_argument("--conv_mode", default="llava_v1", type=str)

    # Number of frames sampled for LITA's temporal reasoning encoder
    parser.add_argument("--num_frames", default=16, type=int)

    # Benchmark video frame rate (GroundMoRe is strictly 6.0 FPS)
    parser.add_argument("--fps", default=6.0, type=float, help="Video FPS (default: 6.0 for GroundMoRe)")

    # Resume mode flag to avoid reprocessing already cached questions
    parser.add_argument("--resume", action="store_true", default=True)

    # Return parsed arguments namespace
    return parser.parse_args()


# ------------------------------------------------------------------------------
# BLOCK 5: Text-to-Timestamp Parsing Utility
# ------------------------------------------------------------------------------
def parse_timestamps(outputs: str, default_duration: float = 10.0):
    """
    Scans the model's decoded text string for timestamp tags in the format '<X.XX>'.
    Returns a sorted list [t_start, t_end] in seconds.
    """
    # Regex pattern matching numeric values wrapped inside angle brackets: e.g. <1.50>
    timestamp_pattern = r'\<(?:(?:\d*\.\d+) | (?:\d+\.?))\>'

    # Find all matches in the output string
    matches = list(re.finditer(timestamp_pattern, outputs, re.VERBOSE))

    # If fewer than 2 timestamps are predicted, fallback to full video duration [0, duration]
    if len(matches) < 2:
        return [0.0, default_duration]

    try:
        # Extract and convert first timestamp match to float (stripping '<' and '>')
        t0 = float(matches[0].group(0)[1:-1])

        # Extract and convert second timestamp match to float
        t1 = float(matches[1].group(0)[1:-1])

        # Return sorted pair [t_start, t_end]
        return [min(t0, t1), max(t0, t1)]
    except Exception:
        # In case of any string casting failure, return safe default boundaries
        return [0.0, default_duration]


# ------------------------------------------------------------------------------
# BLOCK 6: Main Execution Loop - Model Loading and Batch Extraction
# ------------------------------------------------------------------------------
def main():
    # Parse command line arguments
    args = parse_args()

    # Log initial status banner
    print("=" * 75)
    print("STAGE 1: LITA REASONING TEMPORAL LOCALIZATION (RTL)")
    print(f"Model Path  : {args.model_path}")
    print(f"Meta File   : {args.meta_file}")
    print(f"Output Cache: {args.output_cache}")
    print(f"Quantization: 4-bit ({args.load_4bit})")
    print("=" * 75)

    # Verify model checkpoint existence on filesystem
    if not os.path.exists(args.model_path):
        print(f"\n[ERROR] LITA checkpoint not found at: {args.model_path}")
        print("Please run 'bash scripts/download_lita_checkpoint.sh' first.")
        sys.exit(1)

    # Ensure output cache directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_cache)), exist_ok=True)

    # In-memory dictionary for timestamp caching
    cache = {}

    # Load existing cache if resume flag is active
    if args.resume and os.path.exists(args.output_cache):
        try:
            with open(args.output_cache, "r") as f:
                cache = json.load(f)
            print(f"[Resume] Loaded {len(cache)} existing LITA timestamp predictions.")
        except Exception as e:
            print(f"Warning loading cache: {e}")

    # Load benchmark metadata
    with open(args.meta_file, "r") as f:
        meta_data = json.load(f)
    
    # Extract video dictionary from metadata structure
    videos = meta_data.get("videos", meta_data)

    # Build queue of pending questions that need timestamp prediction
    pending = []
    for vid, vinfo in videos.items():
        q_dict = vinfo.get("questions", {})
        for qid, qinfo in q_dict.items():
            # Check if this video_question pair is already present in cache
            if f"{vid}_{qid}" not in cache:
                q_text = qinfo.get("question", "")
                pending.append((vid, str(qid), q_text))

    # Print dataset statistics
    print(f"[Dataset] Total Questions: {len(pending) + len(cache)} | Pending: {len(pending)}")

    # Exit early if all questions have already been extracted
    if not pending:
        print("[SUCCESS] All questions already extracted! Done.")
        return

    # --------------------------------------------------------------------------
    # BLOCK 7: Model Instantiation into GPU VRAM (4-bit BitsAndBytes)
    # --------------------------------------------------------------------------
    print("\n[LITA] Loading LITA-Vicuna-13B model into GPU (4-bit)...")

    # Load tokenizer, quantized model, image processor, and sequence length
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=None,
        model_name="lita-vicuna-13b",
        load_4bit=args.load_4bit,
        device_map="cuda"
    )

    # Put model into evaluation mode (disables dropout layers)
    model.eval()
    print("[LITA] Model loaded successfully!\n")

    # --------------------------------------------------------------------------
    # BLOCK 8: Time Token Vocabulary Construction
    # --------------------------------------------------------------------------
    # Number of discrete time tokens defined in LITA architecture (typically 100)
    num_time_tokens = model.config.num_time_tokens

    # Construct string representations for all time tokens: ['<time_0>', '<time_1>', ...]
    time_tokens = [TIME_TOKEN_TEMPLATE.format(t=x) for x in range(num_time_tokens)]

    # Convert token strings into their integer vocabulary IDs
    time_token_ids = tokenizer.convert_tokens_to_ids(time_tokens)

    # Maximum index offset for continuous time normalization
    max_offset = num_time_tokens - 1

    # Initialize terminal progress bar
    pbar = tqdm(total=len(pending), desc="Predicting Action Timestamps")

    # Counter to track progress between periodic disk writes
    save_counter = 0

    # --------------------------------------------------------------------------
    # BLOCK 9: Inference Loop over Pending Questions
    # --------------------------------------------------------------------------
    for vid, qid, question_text in pending:
        # Create unique composite key
        cache_key = f"{vid}_{qid}"

        # Determine path to video frames
        img_dir = os.path.join(args.video_root, vid, "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(args.video_root, vid)
        
        # Build prompt: instruction for temporal grounding formatted for LITA
        prompt = DEFAULT_IMAGE_TOKEN + f"\nWhen does the following action occur: {question_text}? Output the start and end timestamps."

        # Create conversation history structure using conversation template
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt().strip()

        # Tokenize prompt and convert to CUDA tensor
        input_ids = tokenizer_image_token(prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        
        # Load and preprocess sample video frames
        try:
            # List all valid frame image files in chronological order
            raw_frames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
            num_frames_avail = len(raw_frames)

            # Sample exactly args.num_frames uniformly and transform into normalized tensor
            image_tensor = load_video_frames(img_dir, image_processor, min(args.num_frames, num_frames_avail))

            # Cast tensor to FP16 and send to GPU
            if isinstance(image_tensor, torch.Tensor):
                image_tensor = image_tensor.half().cuda()

            # Ensure batch dimension exists [B, T, C, H, W]
            if image_tensor.ndim == 4:
                image_tensor = image_tensor.unsqueeze(0)

            # Compute total video duration in seconds based on FPS
            duration = num_frames_avail / args.fps
        except Exception:
            # If frame loading fails, fallback to full 10-second duration and continue
            cache[cache_key] = [0.0, 10.0]
            pbar.update(1)
            continue

        # Run autoregressive inference without gradients to conserve VRAM
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                do_sample=False,            # Greedy decoding for deterministic predictions
                temperature=0.0,            # Zero temperature prevents hallucination
                max_new_tokens=64,          # Limit generation length to short timestamp answers
                use_cache=True              # Use KV caching for faster token generation
            )

        # Slice generated tokens past the input prompt length
        output_ids_clean = output_ids[0, input_ids.shape[1]:]

        # ----------------------------------------------------------------------
        # Sub-Block 9A: Decode RTL Discrete Time Tokens into Continuous Timestamps
        # ----------------------------------------------------------------------
        # Find token indices where a special <time_k> token was generated
        indexes = [j for j in range(len(output_ids_clean) - 1) if output_ids_clean[j].item() in time_token_ids]
        new_output_ids = []
        last_processed = -1

        for j in range(len(indexes)):
            # Append preceding non-time tokens
            pred_seq = [int(output_ids_clean[k]) for k in range(last_processed + 1, indexes[j])]
            new_output_ids.extend(pred_seq)
            
            # Decode the discrete time token string, e.g., '<time_35>'
            time_token = tokenizer.decode(output_ids_clean[indexes[j]])

            # Look up its integer index: 35
            time_idx = time_tokens.index(time_token)

            # Map index linearly to continuous time: t = (index * duration) / max_offset
            time_val = float(time_idx) * duration / max_offset

            # Clamp time value within [0, duration]
            time_val = min(max(time_val, 0), duration)

            # Round to 2 decimal places
            time_val = round(time_val, 2)

            # Construct human-readable timestamp tag, e.g., '<3.50>'
            time_str = f"<{time_val}>"

            # Re-encode string tag into tokenizer token IDs
            new_output_ids.extend(tokenizer.encode(time_str, add_special_tokens=False))

            # Update last processed index
            last_processed = indexes[j]

        # Append remaining tokens past the last timestamp token
        pred_seq = [int(x) for x in output_ids_clean[last_processed + 1:]]
        new_output_ids.extend(pred_seq)

        # Decode the fully resolved token string containing '<start>' and '<end>'
        decoded_with_times = tokenizer.decode(new_output_ids, skip_special_tokens=True).strip()

        # Parse start and end timestamps in seconds
        start_t, end_t = parse_timestamps(decoded_with_times, default_duration=duration)

        # Store in cache dictionary
        cache[cache_key] = [float(start_t), float(end_t)]

        # Increment counter and advance progress bar
        save_counter += 1
        pbar.update(1)

        # Periodic disk flush every 10 samples to ensure progress is not lost on crash
        if save_counter >= 10:
            with open(args.output_cache, "w") as f:
                json.dump(cache, f, indent=2)
            save_counter = 0

    # Close progress bar cleanly
    pbar.close()

    # Final cache flush to disk
    with open(args.output_cache, "w") as f:
        json.dump(cache, f, indent=2)

    # Print success banner
    print(f"\n[SUCCESS] LITA Timestamp extraction complete for {len(cache)} questions!")
    print(f"Saved to: {args.output_cache}\n")


# Standard entry point execution check
if __name__ == "__main__":
    main()
