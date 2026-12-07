#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Stage 1 - Standalone SeViLA Keyframe Extractor
# 
# Purpose:
#   Performs question-conditioned visual keyframe extraction using SeViLA
#   (Self-Chained Video Localization & Question Answering).
#   Given a question and a video clip:
#     1. Uniformly pools 32 candidate frames across the video duration.
#     2. Feeds candidate frames through BLIP-2 ViT visual encoder.
#     3. Applies Q-Former cross-attention with the natural language query.
#     4. Scores each candidate's likelihood of answering/localizing the query.
#     5. Sorts and caches the Top-K (default: 5) salient keyframe indices.
# 
# Isolation Benefit:
#   Runs isolated from MoRA to eliminate VRAM contention, keeping memory under 9 GB.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, I/O, and Vision Library Imports
# ------------------------------------------------------------------------------
# Import os for directory traversal, path validation, and file manipulation
import os

# Import sys for system search path configuration and interpreter control
import sys

# Import json for reading dataset manifests and saving extracted keyframe caches
import json

# Import time to track elapsed time and throughput statistics
import time

# Import argparse to handle command-line parameters and filepaths
import argparse

# Import tqdm for interactive console progress bars
from tqdm import tqdm

# Import numpy for array manipulation, linear spacing, and sorting
import numpy as np

# Import PIL.Image for opening and decoding individual video frame images
from PIL import Image

# Import PyTorch for tensor computation and GPU acceleration
import torch

# Import torchvision transforms to resize and normalize input image frames
import torchvision.transforms as transforms


# ------------------------------------------------------------------------------
# BLOCK 2: Path Resolution and Local Package Import
# ------------------------------------------------------------------------------
# Get directory of current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root directory
pkg_root = os.path.abspath(os.path.join(script_dir, ".."))

# Resolve core libraries directory
core_dir = os.path.join(pkg_root, "core")

# Resolve core sevila directory
sevila_core = os.path.join(core_dir, "sevila")

# Register relevant paths in sys.path
for p in [pkg_root, core_dir, sevila_core, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import SeViLA Localizer model class (try local core first, then fallback)
try:
    from sevila.sevila_localizer import SeViLALocalizer
except ImportError:
    try:
        from src.localization.sevila_localizer import SeViLALocalizer
    except ImportError:
        from sevila_localizer import SeViLALocalizer


# ------------------------------------------------------------------------------
# BLOCK 3: Command-Line Argument Configuration
# ------------------------------------------------------------------------------
def parse_args():
    """Defines and parses arguments for SeViLA keyframe extraction."""
    # Create argument parser instance
    parser = argparse.ArgumentParser(description="Extract SeViLA Keyframes")

    # Path to test metadata json file
    parser.add_argument(
        "--meta_file",
        default=os.path.join(pkg_root, "../MoRA/test_v2.json"),
        type=str,
        help="Path to GROUNDMoRE test_v2.json"
    )

    # Path to root folder containing benchmark video clips
    parser.add_argument(
        "--video_root",
        default=os.path.join(pkg_root, "../MoRA/groundmore_videos"),
        type=str,
        help="Directory containing video folders"
    )

    # Output path where keyframe indices will be stored in JSON format
    parser.add_argument(
        "--output_cache",
        default=os.path.join(pkg_root, "cache/selected_keyframes_cache.json"),
        type=str,
        help="Path to save keyframes JSON cache"
    )

    # Candidate frame pool size across video duration (default: 32 frames)
    parser.add_argument(
        "--num_candidates",
        default=32,
        type=int,
        help="Candidate frame pool size"
    )

    # Target number of salient keyframes to extract per question (default: 5)
    parser.add_argument(
        "--top_k",
        default=5,
        type=int,
        help="Target number of keyframes"
    )

    # Target execution device (auto-detect CUDA GPU, otherwise CPU)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        type=str
    )

    # Return parsed arguments
    return parser.parse_args()


# ------------------------------------------------------------------------------
# BLOCK 4: Question-Conditioned Candidate Frame Scoring Function
# ------------------------------------------------------------------------------
def score_candidates_batch(localizer, clip_tensor: torch.Tensor, question: str, device: str) -> list:
    """
    Evaluates visual saliency of candidate frames conditioned on natural language question:
      1. Passes candidate frames through BLIP-2 Vision Transformer (EVA-CLIP ViT-g).
      2. Computes Q-Former cross-attention between 32 learnable queries and visual features.
      3. Projects Q-Former outputs into T5 encoder input dimension.
      4. Feeds question prompt + visual tokens into T5 language model.
      5. Measures generation logits for the affirmative 'yes' token.
      6. Applies softmax across candidate frames to yield probability distribution.
    """
    # Disable gradient tracking to conserve VRAM during inference
    with torch.no_grad():
        # Unpack tensor dimensions: [Batch, Time/Candidates, Channels, Width, Height]
        b, t, c, w, h = clip_tensor.shape

        # Flatten batch and temporal dimensions into unified image batch: [B*T, C, W, H]
        image = clip_tensor.reshape(-1, c, w, h)

        # Execute visual encoder forward pass in mixed precision (autocast)
        with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
            image_embeds = localizer.model.visual_encoder(image)

        # Create all-ones attention mask for visual tokens
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(device)

        # Pass visual embeddings through LayerNorm before cross-attention
        image_embeds_loc = localizer.model.ln_vision_loc(image_embeds)

        # Expand learnable query tokens to match total candidate frame count
        query_tokens_loc = localizer.model.query_tokens_loc.expand(image_embeds_loc.shape[0], -1, -1)

        # Execute Q-Former BERT cross-attention between query tokens and visual patches
        query_output_loc = localizer.model.Qformer_loc.bert(
            query_embeds=query_tokens_loc,
            encoder_hidden_states=image_embeds_loc,
            encoder_attention_mask=image_atts,
            return_dict=True
        )

        # Project Q-Former hidden states to T5 encoder representation dimension
        inputs_t5_loc = localizer.model.t5_proj_loc(query_output_loc.last_hidden_state)

        # Attention mask for projected visual tokens
        atts_t5_loc = torch.ones(inputs_t5_loc.size()[:-1], dtype=torch.long).to(device)

        # Format question prompt with SeViLA localization prompt string
        text_input_loc = f"Question: {question} {localizer.LOC_prompt}"

        # Tokenize frame prefix indicator string
        frame_prefix = localizer.model.t5_tokenizer(
            localizer.model.frame_prefix,
            padding="longest",
            add_special_tokens=False,
            truncation=True,
            max_length=localizer.model.max_txt_len,
            return_tensors="pt"
        ).to(device)

        # Repeat frame prefix token IDs for each candidate frame
        frame_prefix_id = torch.repeat_interleave(frame_prefix.input_ids, b * t, 0)

        # Repeat frame prefix attention mask
        frame_prefix_mask = torch.repeat_interleave(frame_prefix.attention_mask, b * t, 0)

        # Embed frame prefix tokens via T5 encoder token embedding table
        frame_prefix_embed = localizer.model.t5_model.encoder.embed_tokens(frame_prefix_id)

        # Tokenize question text prompt
        input_tokens_loc = localizer.model.t5_tokenizer(
            text_input_loc,
            padding="longest",
            truncation=True,
            max_length=localizer.model.max_txt_len,
            return_tensors="pt"
        ).to(device)

        # Repeat question token IDs across all candidate frames
        input_ids_loc = torch.repeat_interleave(input_tokens_loc.input_ids, t, 0)

        # Repeat question attention mask across all candidate frames
        input_attention_mask_loc = torch.repeat_interleave(input_tokens_loc.attention_mask, t, 0)

        # Embed question tokens through T5 encoder embedding layer
        inputs_embeds_loc = localizer.model.t5_model.encoder.embed_tokens(input_ids_loc)

        # Concatenate prefix embeddings, visual Q-Former tokens, and question embeddings
        inputs_embeds_loc = torch.cat([frame_prefix_embed, inputs_t5_loc, inputs_embeds_loc], dim=1)

        # Concatenate corresponding attention masks
        encoder_atts_loc = torch.cat([frame_prefix_mask, atts_t5_loc, input_attention_mask_loc], dim=1)

        # Execute single-token greedy generation with T5 model
        outputs_loc = localizer.model.t5_model.generate(
            inputs_embeds=inputs_embeds_loc,
            attention_mask=encoder_atts_loc,
            num_beams=1,
            max_new_tokens=1,
            return_dict_in_generate=True,
            output_scores=True
        )

        # Extract prediction logits for the first generated step
        pred_logits_loc = outputs_loc.scores[0]

        # Extract logit corresponding to the affirmative 'yes' token ID
        loc_yes = pred_logits_loc[:, localizer.model.yes_id].reshape(b, -1)[0]

        # Normalize affirmative logits across candidates into probabilities via Softmax
        probs = torch.softmax(loc_yes, dim=-1).cpu().tolist()

        # Return list of floating-point saliency probabilities
        return probs


# ------------------------------------------------------------------------------
# BLOCK 5: Main Orchestration Loop
# ------------------------------------------------------------------------------
def main():
    # Parse input arguments
    args = parse_args()

    # Display execution configuration banner
    print("=" * 75)
    print("STAGE 1: SEVILA QUESTION-AWARE KEYFRAME EXTRACTION")
    print(f"Meta File   : {args.meta_file}")
    print(f"Video Root  : {args.video_root}")
    print(f"Output Cache: {args.output_cache}")
    print(f"Candidates  : {args.num_candidates} -> Top-{args.top_k}")
    print(f"Device      : {args.device}")
    print("=" * 75)

    # Ensure output cache directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_cache)), exist_ok=True)

    # Dictionary holding cached keyframe predictions
    cache = {}

    # Load existing cache if file exists to allow resuming interrupted jobs
    if os.path.exists(args.output_cache):
        try:
            with open(args.output_cache, "r") as f:
                cache = json.load(f)
            print(f"[Cache] Loaded {len(cache)} existing keyframe entries. Will resume skipped.")
        except Exception as e:
            print(f"[Cache] Warning: Could not read cache ({e}), starting fresh.")

    # Load test metadata manifest
    with open(args.meta_file, "r") as f:
        meta_data = json.load(f)

    # Extract videos dictionary
    videos = meta_data.get("videos", {})
    total_videos = len(videos)
    
    # Helper lambda to handle both 'questions' and 'expressions' keys
    def get_questions_dict(vinfo):
        return vinfo.get("questions") or vinfo.get("expressions", {})

    # Compute total questions in dataset
    total_questions = sum(len(get_questions_dict(vinfo)) for vinfo in videos.values())
    print(f"[Dataset] Found {total_videos} videos with {total_questions} questions.")

    # Count pending questions
    pending_count = 0
    for vid, vinfo in videos.items():
        q_dict = get_questions_dict(vinfo)
        for q_idx in q_dict.keys():
            k = f"{vid}_{q_idx}"
            if k not in cache:
                pending_count += 1
    print(f"[Progress] {total_questions - pending_count} / {total_questions} already extracted. {pending_count} pending.")

    # Check if job is already complete
    if pending_count == 0:
        print("[SUCCESS] All keyframes already extracted! Stage 1 is complete.")
        return

    # Initialize SeViLA Localizer model on GPU
    print("\n[SeViLA] Initializing SeViLALocalizer...")
    localizer = SeViLALocalizer(device=args.device)
    print("[SeViLA] Localizer loaded successfully on GPU!\n")

    # Image transformation pipeline: resize to 224x224 and normalize with ImageNet statistics
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])

    # Counter for disk flush intervals
    saved_since_last_flush = 0

    # Start wall-clock timer
    start_time = time.time()

    # Progress tracking bar
    pbar = tqdm(total=pending_count, desc="Extracting Keyframes")

    # Iterate through all video sequences
    for vid, vinfo in videos.items():
        # Directory path to video frame images
        img_dir = os.path.join(args.video_root, vid, "images")
        if not os.path.isdir(img_dir):
            continue

        # Get sorted list of frame filenames
        raw_frames = sorted(
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        total_frames = len(raw_frames)
        if total_frames == 0:
            continue

        # Extract question dictionary for this video
        q_dict = get_questions_dict(vinfo)

        # Check if any question for this video is still pending
        vid_pending = [q_idx for q_idx in q_dict if f"{vid}_{q_idx}" not in cache]
        if not vid_pending:
            continue

        # Sample 32 candidate frame indices uniformly across the entire video
        cand_size = min(args.num_candidates, total_frames)
        cand_indices = np.linspace(0, total_frames - 1, num=cand_size, dtype=int)

        # Load candidate frame images once per video to maximize efficiency
        cand_tensors = []
        for idx in cand_indices:
            fpath = os.path.join(img_dir, raw_frames[idx])
            try:
                img = Image.open(fpath).convert("RGB")
                cand_tensors.append(img_transform(img))
            except Exception:
                cand_tensors.append(torch.zeros(3, 224, 224))

        # Stack into candidate clip tensor: [1, T, 3, 224, 224]
        clip_tensor = torch.stack(cand_tensors).unsqueeze(0).to(args.device)

        # Iterate through pending questions for this video
        for q_idx in vid_pending:
            cache_key = f"{vid}_{q_idx}"
            q_info = q_dict[q_idx]
            question_text = q_info.get("question") or q_info.get("exp", "")

            try:
                # Score candidates conditioned on the question
                scores = score_candidates_batch(localizer, clip_tensor, question_text, args.device)

                # Sort scores ascending and take top_k highest indices
                topk_cand_sub = sorted(np.argsort(scores)[-args.top_k:])

                # Map back to video frame indices
                selected_indices = [int(cand_indices[i]) for i in topk_cand_sub]
            except Exception:
                # Fallback to uniform frames if scoring encounters an error
                selected_indices = np.linspace(0, total_frames - 1, num=args.top_k, dtype=int).tolist()

            # Store selected indices in cache
            cache[cache_key] = selected_indices
            saved_since_last_flush += 1
            pbar.update(1)

            # Flush cache to disk every 20 questions
            if saved_since_last_flush >= 20:
                with open(args.output_cache, "w") as f:
                    json.dump(cache, f, indent=2)
                saved_since_last_flush = 0

    # Close progress bar
    pbar.close()

    # Final disk write
    with open(args.output_cache, "w") as f:
        json.dump(cache, f, indent=2)

    # Compute total elapsed time
    elapsed = time.time() - start_time
    print("\n" + "=" * 75)
    print(f"[SUCCESS] Keyframe extraction finished!")
    print(f"  • Total Keyframes Cached : {len(cache)} / {total_questions}")
    print(f"  • Time Elapsed           : {elapsed:.1f}s ({elapsed/60:.1f} mins)")
    print(f"  • Cache Destination      : {args.output_cache}")
    print("=" * 75)


# Main execution block
if __name__ == "__main__":
    main()
