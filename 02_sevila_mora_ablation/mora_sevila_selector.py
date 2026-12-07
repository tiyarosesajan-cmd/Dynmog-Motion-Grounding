#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: MoRA + SeViLA Frame Selector Module (Experiment A Ablation)
# 
# Purpose:
#   Bridges SeViLA Question-Aware Visual Keyframe Selection with MoRA's Spatiotemporal
#   Reasoner. Replaces blind uniform linspace sampling np.linspace(0, N-1, 5) with
#   question-conditioned Top-K keyframes selected via BLIP-2 Q-Former cross-attention.
# 
# Fallback Protocol:
#   Guarantees seamless fallback to uniform sampling if SeViLA cache or model misses.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Logging, and Machine Learning Imports
# ------------------------------------------------------------------------------
# Import os for directory checks, path manipulation, and environment checks
import os

# Import sys to modify Python interpreter search paths
import sys

# Import json for loading cached keyframe selections from disk
import json

# Import logging for reporting initialization and runtime events
import logging

# Import NumPy for numerical array operations and linspace interpolation
import numpy as np

# Import PyTorch for tensor manipulations and model inference
import torch

# Import PIL.Image for opening and preprocessing frame images
from PIL import Image

# Import typing primitives for clear function signatures
from typing import List, Tuple, Dict, Optional


# ------------------------------------------------------------------------------
# BLOCK 2: Dynamic Path Resolution and Core Package Setup
# ------------------------------------------------------------------------------
# Resolve directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
package_root = os.path.dirname(script_dir)

# Resolve core libraries directory
core_dir = os.path.join(package_root, "core")

# Resolve core sevila directory
sevila_core = os.path.join(core_dir, "sevila")

# Register directories in sys.path
for p in [package_root, core_dir, sevila_core, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)


# ------------------------------------------------------------------------------
# BLOCK 3: MoRASeViLASelector Class Definition and Initialization
# ------------------------------------------------------------------------------
class MoRASeViLASelector:
    """
    Question-Aware Keyframe Selector for MoRA:
    Evaluates candidate video frames against the given natural language question.
    Selects Top-K most relevant keyframes sorted chronologically.
    Guarantees seamless fallback to uniform sampling if SeViLA is unavailable.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,                       # Path to SeViLA pretrained weights
        device: str = "cuda" if torch.cuda.is_available() else "cpu", # Execution device
        cache_path: Optional[str] = None,                            # Path to precomputed keyframe JSON cache
        load_model: bool = False                                     # Whether to instantiate live model
    ):
        # Store execution device
        self.device = device

        # Store or derive checkpoint path
        self.checkpoint_path = checkpoint_path or os.path.join(
            package_root, "checkpoints/sevila_pretrained.pth"
        )

        # Store cache path
        self.cache_path = cache_path

        # In-memory dictionary holding cached keyframe predictions
        self.cache: Dict[str, List[int]] = {}

        # Localizer model reference (lazy-loaded on demand)
        self.localizer = None

        # ----------------------------------------------------------------------
        # Sub-Block 3A: Load Precomputed Keyframe Cache
        # ----------------------------------------------------------------------
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                # Open and parse keyframe cache JSON
                with open(self.cache_path, "r") as f:
                    self.cache = json.load(f)
                # Print confirmation of loaded entries
                print(f"[MoRASeViLASelector] Loaded {len(self.cache)} cached keyframe selections.")
            except Exception as e:
                # Log warning on cache loading failure
                print(f"[MoRASeViLASelector] Warning: Could not read cache ({e}).")

        # Initialize SeViLA model weights if explicitly requested
        if load_model:
            self._init_localizer()

    # --------------------------------------------------------------------------
    # BLOCK 4: On-Demand SeViLALocalizer Instantiation
    # --------------------------------------------------------------------------
    def _init_localizer(self):
        """Initializes SeViLALocalizer model weights on demand."""
        # Return if localizer is already initialized
        if self.localizer is not None:
            return

        try:
            # Import localizer class from core or fallback
            try:
                from sevila.sevila_localizer import SeViLALocalizer
            except ImportError:
                from src.localization.sevila_localizer import SeViLALocalizer

            # Print loading status
            print(f"[MoRASeViLASelector] Initializing SeViLALocalizer on {self.device}...")

            # Instantiate model
            self.localizer = SeViLALocalizer(
                checkpoint_path=self.checkpoint_path,
                device=self.device
            )

            # Confirm readiness
            print("[MoRASeViLASelector] SeViLALocalizer ready.")
        except Exception as e:
            # Fallback to cache/linspace if model weights are unavailable
            print(f"[MoRASeViLASelector] Warning: Could not initialize SeViLALocalizer ({e}). Falling back to cache/linspace.")
            self.localizer = None

    # --------------------------------------------------------------------------
    # BLOCK 5: Keyframe Selection Method
    # --------------------------------------------------------------------------
    def select_frames(
        self,
        images_dir: str,          # Directory containing frame image files
        question: str,            # Natural language query text
        video_id: str = "",       # Video identifier string
        question_id: str = "",    # Question ID string
        num_candidates: int = 32, # Pool size of candidate frames (default: 32)
        top_k: int = 5            # Frame budget (default: 5)
    ) -> Tuple[List[str], List[int], str]:
        """
        Selects Top-K frames for a video conditioned on the question.
        Returns: (selected_filenames, selected_indices, selection_method)
        """
        # Read and sort all frame image files in chronological order
        raw_frames = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        # Count total frames available in directory
        total_frames = len(raw_frames)

        # Return empty lists if no frames exist
        if total_frames == 0:
            return [], [], "empty"

        # Construct composite cache key
        cache_key = f"{video_id}_{question_id}" if video_id and question_id else video_id

        # ----------------------------------------------------------------------
        # Sub-Block 5A: Tier 1 - Precomputed SeViLA Cache Lookup
        # ----------------------------------------------------------------------
        if cache_key and cache_key in self.cache:
            # Retrieve cached integer indices
            cached_indices = self.cache[cache_key]

            # Validate indices are strictly within valid video range
            valid_indices = [idx for idx in cached_indices if 0 <= idx < total_frames]

            # If cache contains exactly top_k valid frames, return them
            if len(valid_indices) == top_k:
                selected_frames = [raw_frames[i] for i in sorted(valid_indices)]
                return selected_frames, sorted(valid_indices), "sevila_cached"

        # ----------------------------------------------------------------------
        # Sub-Block 5B: Tier 2 - On-the-Fly Live SeViLA Inference
        # ----------------------------------------------------------------------
        if self.localizer is not None:
            try:
                # Sample candidate pool size (up to 32 frames)
                cand_pool_size = min(num_candidates, total_frames)

                # Form linearly spaced candidate frame indices
                cand_indices = np.linspace(0, total_frames - 1, num=cand_pool_size, dtype=int)
                
                # Load candidate images into memory
                cand_images = []
                for idx in cand_indices:
                    img_path = os.path.join(images_dir, raw_frames[idx])
                    cand_images.append(Image.open(img_path).convert("RGB"))

                # Transform images into tensor of shape [1, T, 3, 224, 224]
                clip_tensor = torch.stack([
                    self.localizer.transform(img) for img in cand_images
                ]).unsqueeze(0).to(self.device)

                # Compute question-conditioned saliency scores
                scores = self._score_candidates(clip_tensor, question)
                
                # Pick top_k highest score indices
                topk_cand_sub_indices = np.argsort(scores)[-top_k:]

                # Sort indices chronologically
                topk_cand_sub_indices = sorted(topk_cand_sub_indices)

                # Map back to video frame indices
                selected_indices = [int(cand_indices[i]) for i in topk_cand_sub_indices]

                # Extract corresponding image filenames
                selected_frames = [raw_frames[i] for i in selected_indices]

                # Update in-memory cache
                if cache_key:
                    self.cache[cache_key] = selected_indices

                # Return live selection
                return selected_frames, selected_indices, "sevila_live"
            except Exception as e:
                # Log error and fall through to uniform fallback
                print(f"[MoRASeViLASelector] Live scoring error ({e}). Using uniform fallback.")

        # ----------------------------------------------------------------------
        # Sub-Block 5C: Tier 3 - Uniform Temporal Linspace (MoRA Baseline Protocol)
        # ----------------------------------------------------------------------
        # Linearly space top_k frames from frame 0 to total_frames - 1
        fallback_indices = np.linspace(0, total_frames - 1, num=top_k, dtype=int).tolist()

        # Map indices to image filenames
        fallback_frames = [raw_frames[i] for i in fallback_indices]

        # Return uniform fallback
        return fallback_frames, fallback_indices, "uniform_fallback"

    # --------------------------------------------------------------------------
    # BLOCK 6: Internal Candidate Scoring Method
    # --------------------------------------------------------------------------
    def _score_candidates(self, clip_tensor: torch.Tensor, question: str) -> List[float]:
        """Internal scoring using SeViLA Q-Former cross-attention."""
        # Disable gradient computation
        with torch.no_grad():
            # Unpack dimensions
            b, t, c, w, h = clip_tensor.shape

            # Reshape into flat image batch
            image = clip_tensor.reshape(-1, c, w, h)
            
            # Pass through visual encoder in mixed precision
            with torch.amp.autocast(device_type="cuda" if "cuda" in str(self.device) else "cpu"):
                image_embeds = self.localizer.model.visual_encoder(image)

            # All-ones attention mask
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(self.device)
            
            # Layer normalization
            image_embeds_loc = self.localizer.model.ln_vision_loc(image_embeds)

            # Expand learnable query tokens
            query_tokens_loc = self.localizer.model.query_tokens_loc.expand(image_embeds_loc.shape[0], -1, -1)

            # Q-Former cross-attention pass
            query_output_loc = self.localizer.model.Qformer_loc.bert(
                query_embeds=query_tokens_loc,
                encoder_hidden_states=image_embeds_loc,
                encoder_attention_mask=image_atts,
                return_dict=True
            )

            # Project to T5 encoder representation
            inputs_t5_loc = self.localizer.model.t5_proj_loc(query_output_loc.last_hidden_state)

            # T5 attention mask
            atts_t5_loc = torch.ones(inputs_t5_loc.size()[:-1], dtype=torch.long).to(self.device)

            # Build question prompt
            text_input_loc = f"Question: {question} {self.localizer.LOC_prompt}"

            # Tokenize frame prefix
            frame_prefix = self.localizer.model.t5_tokenizer(
                self.localizer.model.frame_prefix,
                padding="longest",
                add_special_tokens=False,
                truncation=True,
                max_length=self.localizer.model.max_txt_len,
                return_tensors="pt"
            ).to(self.device)

            # Repeat prefix token IDs
            frame_prefix_id = torch.repeat_interleave(frame_prefix.input_ids, b * t, 0)

            # Repeat prefix mask
            frame_prefix_mask = torch.repeat_interleave(frame_prefix.attention_mask, b * t, 0)

            # Embed prefix tokens
            frame_prefix_embed = self.localizer.model.t5_model.encoder.embed_tokens(frame_prefix_id)

            # Tokenize question text
            input_tokens_loc = self.localizer.model.t5_tokenizer(
                text_input_loc,
                padding="longest",
                truncation=True,
                max_length=self.localizer.model.max_txt_len,
                return_tensors="pt"
            ).to(self.device)

            # Repeat question IDs
            input_ids_loc = torch.repeat_interleave(input_tokens_loc.input_ids, t, 0)

            # Repeat question mask
            input_attention_mask_loc = torch.repeat_interleave(input_tokens_loc.attention_mask, t, 0)

            # Embed question tokens
            inputs_embeds_loc = self.localizer.model.t5_model.encoder.embed_tokens(input_ids_loc)

            # Concatenate prefix, visual tokens, and question embeddings
            inputs_embeds_loc = torch.cat([frame_prefix_embed, inputs_t5_loc, inputs_embeds_loc], dim=1)

            # Concatenate attention masks
            encoder_atts_loc = torch.cat([frame_prefix_mask, atts_t5_loc, input_attention_mask_loc], dim=1)

            # Run greedy 1-token generation
            outputs_loc = self.localizer.model.t5_model.generate(
                inputs_embeds=inputs_embeds_loc,
                attention_mask=encoder_atts_loc,
                num_beams=1,
                max_new_tokens=1,
                return_dict_in_generate=True,
                output_scores=True
            )

            # Extract prediction logits
            pred_logits_loc = outputs_loc.scores[0]

            # Extract 'yes' token logits
            loc_yes = pred_logits_loc[:, self.localizer.model.yes_id].reshape(b, -1)[0]

            # Softmax normalization across candidate frames
            probs = torch.softmax(loc_yes, dim=-1).cpu().tolist()

            # Return saliency probability list
            return probs

    # --------------------------------------------------------------------------
    # BLOCK 7: Cache Persistence Method
    # --------------------------------------------------------------------------
    def save_cache(self, path: Optional[str] = None):
        """Saves in-memory cache to disk JSON file."""
        # Determine save file destination
        save_file = path or self.cache_path

        # If path provided and cache contains entries, save to disk
        if save_file and self.cache:
            os.makedirs(os.path.dirname(save_file), exist_ok=True)
            with open(save_file, "w") as f:
                json.dump(self.cache, f, indent=2)
            print(f"[MoRASeViLASelector] Saved {len(self.cache)} entries to {save_file}.")
