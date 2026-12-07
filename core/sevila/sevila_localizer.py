#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: SeViLA Question-Aware Localizer & Reverse-Chain Module
# 
# Purpose:
#   Provides question-conditioned video keyframe extraction and spatial grounding:
#     1. Encodes candidate video frames with frozen EVA ViT-G visual encoder.
#     2. Conditions visual features on the natural language query via Qformer_loc.
#     3. Scores frame relevance via T5 language model 'yes' token probability.
#     4. Selects Top-K salient keyframes for downstream spatiotemporal reasoning.
#     5. Supports reverse-chain parameter refinement from downstream pseudo-labels.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, PyTorch, and Vision Imports
# ------------------------------------------------------------------------------
# Import os for directory checks and path operations
import os

# Import sys to modify Python interpreter search paths
import sys

# Import PyTorch for tensor manipulation and neural network execution
import torch

# Import torch.nn for neural loss functions
import torch.nn as nn

# Import torchvision transforms for image normalization and resizing
from torchvision import transforms

# Import typing primitives for clear function signatures
from typing import List, Dict, Tuple, Optional, Union, Any


# ------------------------------------------------------------------------------
# BLOCK 2: LAVIS Framework and Path Resolution
# ------------------------------------------------------------------------------
# Resolve directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve parent package root
package_root = os.path.dirname(os.path.dirname(script_dir))

# Resolve workspace root and SeViLA implementations folder
workspace_root = package_root
sevila_root = os.path.join(workspace_root, "checkpoints")

# Add relevant paths to sys.path
for p in [workspace_root, package_root, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import LAVIS video processing utilities and SeViLA neural network definition
try:
    from lavis.processors import transforms_video
    from lavis.datasets.data_utils import load_video_demo
    from lavis.processors.blip_processors import ToUint8, ToTHWC
    from lavis.models.sevila_models.sevila import SeViLA
except ImportError:
    pass


# ------------------------------------------------------------------------------
# BLOCK 3: SeViLALocalizer Class Definition and Initialization
# ------------------------------------------------------------------------------
class SeViLALocalizer:
    """
    Question-Aware Localizer & Reverse-Chain Self-Refinement:
    - Encodes N candidate video frames with frozen EVA ViT-G.
    - Conditions visual features on Question using Qformer_loc.
    - Scores relevance via T5 'yes' token probability.
    - Selects Top-K frames for downstream reasoning (MoRA).
    - Refines Qformer_loc via reverse-chain feedback.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,                       # Path to SeViLA pretrained checkpoint
        device: str = "cuda" if torch.cuda.is_available() else "cpu" # Hardware execution device
    ):
        # Store device
        self.device = device

        # Target image resolution for BLIP-2 visual encoder (224x224)
        self.img_size = 224

        # Resolve checkpoint path
        self.checkpoint_path = checkpoint_path or os.path.join(
            package_root, "checkpoints/sevila_pretrained.pth"
        )

        # Standard localization prompt query template
        self.LOC_prompt = "Does the information within the frame provide the necessary details to accurately answer the given question?"

        # Print initialization banner
        print(f"[SeViLALocalizer] Initializing on {self.device}...")

        # Instantiate SeViLA model architecture
        self.model = SeViLA(
            img_size=self.img_size,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision="fp16",
            freeze_vit=True,
            num_query_token=32,
            t5_model="google/flan-t5-xl",
            prompt="",
            max_txt_len=77,
            apply_lemmatizer=False,
            frame_num=4,
            answer_num=5,
            task="freeze_loc_freeze_qa_vid",
        )

        # Load pretrained weights from checkpoint file
        if os.path.exists(self.checkpoint_path):
            self.model.load_checkpoint(url_or_filename=self.checkpoint_path)

        # Send model to hardware device
        if self.device == "cpu":
            self.model = self.model.float()
        else:
            self.model = self.model.to(self.device)

        # Set model to evaluation mode
        self.model.eval()

        # Video frame normalization statistics matching ImageNet distribution
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        normalize = transforms.Normalize(mean, std)

        # Build transform pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])

        # Confirmation of model readiness
        print("[SeViLALocalizer] Localizer ready for downstream integration.")

    # --------------------------------------------------------------------------
    # BLOCK 4: Question-Conditioned Keyframe Selection Method
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def select_keyframes(
        self,
        video_path: str,          # Filepath to input video
        question: str,            # Natural language reasoning query
        num_candidates: int = 32, # Number of candidate frames evaluated (default 32)
        top_k: int = 5            # Frame budget to return (default 5)
    ) -> Dict[str, Any]:
        """
        Scores candidate video frames and selects Top-K question-relevant frames.
        """
        # Load video frames using demo helper
        raw_clip, indices, fps, vlen = load_video_demo(
            video_path=video_path,
            n_frms=num_candidates,
            height=self.img_size,
            width=self.img_size,
            sampling="uniform"
        )

        # Compute total duration in seconds
        duration = vlen / fps

        # Apply transformation to frames
        clip = self.transform(raw_clip.permute(1, 0, 2, 3))

        # Ensure shape conforms to [1, T, 3, H, W]
        if clip.shape[0] == 3:
            clip = clip.permute(1, 0, 2, 3).unsqueeze(0)
        elif clip.ndim == 4:
            clip = clip.unsqueeze(0)

        # Move clip tensor to device
        clip = clip.float().to(self.device)

        # Unpack tensor dimensions
        b, t, c, w, h = clip.shape

        # Reshape to image batch
        image = clip.reshape(-1, c, w, h)

        # ----------------------------------------------------------------------
        # Sub-Block 4A: Visual Feature Extraction via EVA ViT-G
        # ----------------------------------------------------------------------
        with torch.amp.autocast(device_type="cuda" if "cuda" in str(self.device) else "cpu"):
            image_embeds = self.model.visual_encoder(image)

        # Create visual attention mask
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(self.device)

        # ----------------------------------------------------------------------
        # Sub-Block 4B: Q-Former Cross-Attention Conditioning
        # ----------------------------------------------------------------------
        # Apply layer normalization
        image_embeds_loc = self.model.ln_vision_loc(image_embeds)

        # Expand query tokens across candidate images
        query_tokens_loc = self.model.query_tokens_loc.expand(image_embeds_loc.shape[0], -1, -1)

        # Execute Q-Former BERT cross-attention
        query_output_loc = self.model.Qformer_loc.bert(
            query_embeds=query_tokens_loc,
            encoder_hidden_states=image_embeds_loc,
            encoder_attention_mask=image_atts,
            return_dict=True
        )

        # Project Q-Former states to T5 representation
        inputs_t5_loc = self.model.t5_proj_loc(query_output_loc.last_hidden_state)

        # Attention mask for T5 visual tokens
        atts_t5_loc = torch.ones(inputs_t5_loc.size()[:-1], dtype=torch.long).to(self.device)

        # ----------------------------------------------------------------------
        # Sub-Block 4C: T5 Language Model Generation and Saliency Scoring
        # ----------------------------------------------------------------------
        # Build prompt string
        text_input_loc = f"Question: {question} {self.LOC_prompt}"

        # Run forward pass with mixed precision
        with torch.amp.autocast(device_type="cuda" if "cuda" in str(self.device) else "cpu", dtype=torch.bfloat16):
            # Tokenize frame prefix
            frame_prefix = self.model.t5_tokenizer(
                self.model.frame_prefix,
                padding="longest",
                add_special_tokens=False,
                truncation=True,
                max_length=self.model.max_txt_len,
                return_tensors="pt"
            ).to(self.device)

            # Repeat prefix token IDs
            frame_prefix_id = torch.repeat_interleave(frame_prefix.input_ids, b * t, 0)

            # Repeat prefix mask
            frame_prefix_mask = torch.repeat_interleave(frame_prefix.attention_mask, b * t, 0)

            # Embed prefix tokens
            frame_prefix_embed = self.model.t5_model.encoder.embed_tokens(frame_prefix_id)

            # Tokenize question text
            input_tokens_loc = self.model.t5_tokenizer(
                text_input_loc,
                padding="longest",
                truncation=True,
                max_length=self.model.max_txt_len,
                return_tensors="pt"
            ).to(self.device)

            # Repeat question IDs
            input_ids_loc = torch.repeat_interleave(input_tokens_loc.input_ids, t, 0)

            # Repeat question mask
            input_attention_mask_loc = torch.repeat_interleave(input_tokens_loc.attention_mask, t, 0)

            # Embed question tokens
            inputs_embeds_loc = self.model.t5_model.encoder.embed_tokens(input_ids_loc)

            # Concatenate prefix, visual tokens, and question embeddings
            inputs_embeds_loc = torch.cat([frame_prefix_embed, inputs_t5_loc, inputs_embeds_loc], dim=1)

            # Concatenate attention masks
            encoder_atts_loc = torch.cat([frame_prefix_mask, atts_t5_loc, input_attention_mask_loc], dim=1)

            # Execute greedy 1-token generation
            outputs_loc = self.model.t5_model.generate(
                inputs_embeds=inputs_embeds_loc,
                attention_mask=encoder_atts_loc,
                num_beams=1,
                max_new_tokens=1,
                return_dict_in_generate=True,
                output_scores=True
            )

        # Extract prediction logits
        pred_logits_loc = outputs_loc.scores[0]

        # Extract logits for affirmative 'yes' token
        loc_yes = pred_logits_loc[:, self.model.yes_id].reshape(b, -1)[0]

        # Softmax normalization across candidates
        probs = torch.softmax(loc_yes, dim=-1).cpu().tolist()

        # ----------------------------------------------------------------------
        # Sub-Block 4D: Top-K Frame Selection
        # ----------------------------------------------------------------------
        # Extract indices of top-k highest scores
        topk_indices = torch.topk(loc_yes, min(top_k, t)).indices.cpu().tolist()

        # Sort indices chronologically
        sorted_topk = sorted(topk_indices)

        # Map to native video frame indices
        topk_video_frames = [indices[i] for i in sorted_topk]

        # Map to seconds timestamps
        topk_timestamps = [round((f / vlen) * duration, 2) for f in topk_video_frames]

        # Slice selected raw frames: [K, 3, H, W]
        selected_frames = raw_clip[:, sorted_topk, :, :].permute(1, 0, 2, 3)

        # Return results dictionary
        return {
            "scores": [round(float(s), 4) for s in probs],
            "topk_sampled_indices": sorted_topk,
            "topk_video_frame_indices": topk_video_frames,
            "topk_timestamps": topk_timestamps,
            "selected_clip": selected_frames,
            "fps": fps,
            "total_frames": vlen,
            "duration_seconds": round(duration, 2)
        }

    # --------------------------------------------------------------------------
    # BLOCK 5: Reverse-Chain Self-Refinement Step
    # --------------------------------------------------------------------------
    def refine_step(
        self,
        candidate_logits: torch.Tensor,    # Localizer relevance logits (T,)
        pseudo_labels: torch.Tensor,       # Downstream MoRA action labels (T,) in {0, 1}
        optimizer: torch.optim.Optimizer   # Optimizer configuring localizer parameters
    ) -> float:
        """
        Updates Qformer_loc and t5_proj_loc using pseudo-labels generated by downstream MoRA.
        """
        # Binary cross entropy loss with logits
        bce_loss_fn = nn.BCEWithLogitsLoss()

        # Compute loss
        loss = bce_loss_fn(candidate_logits, pseudo_labels.float())

        # Zero gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Gradient update step
        optimizer.step()

        # Return scalar loss
        return float(loss.item())


# ------------------------------------------------------------------------------
# BLOCK 6: Module Testing Main Block
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Test instantiation
    print("Testing SeViLALocalizer module structure...")
    localizer = SeViLALocalizer()
    print("Initialization verified.")
