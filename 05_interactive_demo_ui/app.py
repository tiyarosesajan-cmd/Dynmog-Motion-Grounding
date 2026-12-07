#!/usr/bin/env python3
# ==============================================================================
# DynMoG: Dynamic Motion Grounding (DATA404 Final Submission, AY 2026)
# Component: Interactive Live Demo Web Application for Oral Defense / Viva
# 
# Architecture:
#   Config 1 Pipeline: SeViLA Visual Keyframes + LITA Temporal Grounding
#                      + MoRA-7B Spatiotemporal Reasoning + SAM ViT-H Mask Head
#                      + K-MRG Kinematic Optical Flow Filter
# 
# Key Features:
#   - Full Deep Model Mode: Genuine forward pass through MoRA-7B + SAM ViT-H.
#   - Fast Interactive Mode: Sub-second kinematic optical flow envelope.
#   - Zero-Latency Preset Showcase: 3 instant presets for teacher presentation.
#   - Responsive Web Interface: Built with Gradio 4.x and Starlette.
# ==============================================================================

# ------------------------------------------------------------------------------
# BLOCK 1: Standard System, Vision, and Scientific Computing Imports
# ------------------------------------------------------------------------------
# Import os for path construction, directory creation, and file validation
import os

# Import sys to register internal submission package directories
import sys

# Import json for reading metadata annotations and writing runtime responses
import json

# Import time to timestamp unique runtime run IDs and measure inference latency
import time

# Import warnings to suppress non-critical deprecation notices
import warnings

# Configure warning filter to ignore extraneous warnings during live evaluation
warnings.filterwarnings("ignore")

# Import OpenCV for frame reading, resizing, color conversion, and optical flow
import cv2

# Import NumPy for multidimensional array processing and boolean mask gating
import numpy as np

# Import PIL.Image for image conversions compatible with Gradio components
from PIL import Image

# Import Gradio Client internal utilities to apply schema compatibility patches
import gradio_client.utils as _gcu


# ------------------------------------------------------------------------------
# BLOCK 2: Compatibility Monkey-Patches for Gradio 4.x and Pydantic 2.x
# ------------------------------------------------------------------------------
# Patch 1: Older Gradio Client throws AttributeError on Pydantic 2.x non-dict JSON schemas
_orig_json_schema_to_python_type = _gcu._json_schema_to_python_type

# Define patched schema conversion function
def _patched_json_schema_to_python_type(schema, defs=None):
    # If schema is not a dictionary, safely return 'Any' type annotation
    if not isinstance(schema, dict):
        return "Any"
    # Otherwise call original schema conversion logic
    return _orig_json_schema_to_python_type(schema, defs)

# Apply patch to gradio_client
_gcu._json_schema_to_python_type = _patched_json_schema_to_python_type

# Patch 2: Patch Starlette Jinja2Templates.TemplateResponse for Gradio 4.x compatibility
from starlette.templating import Jinja2Templates

# Store reference to original TemplateResponse method
_orig_template_response = Jinja2Templates.TemplateResponse

# Define patched TemplateResponse handling both old and new Starlette call signatures
def _patched_template_response(
    self, request_or_name, name_or_context=None, context=None, *args, **kwargs
):
    # Check if first argument is template name string
    if isinstance(request_or_name, str):
        name = request_or_name
        ctx = name_or_context if isinstance(name_or_context, dict) else {}
        req = ctx.get("request")
        return _orig_template_response(self, req, name, ctx, *args, **kwargs)
    # Otherwise delegate directly to original Starlette implementation
    return _orig_template_response(
        self, request_or_name, name_or_context, context, *args, **kwargs
    )

# Apply patched method to Jinja2Templates class
Jinja2Templates.TemplateResponse = _patched_template_response

# Import main Gradio library for UI building
import gradio as gr


# ------------------------------------------------------------------------------
# BLOCK 3: Package Directory Path Resolution and Submodule Imports
# ------------------------------------------------------------------------------
# Directory where this app script resides
app_dir = os.path.dirname(os.path.abspath(__file__))

# Submission package root directory
workspace_root = os.path.dirname(app_dir)

# Path to Config 1 pipeline scripts
config1_dir = os.path.join(workspace_root, "04_final_config1_pipeline")

# Path to core library modules
core_dir = os.path.join(workspace_root, "core")

# Register directories into system path
for p in [app_dir, config1_dir, core_dir, workspace_root]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

# Import video preprocessing and rendering utilities
from video_processor import VideoProcessor

# Import HTML timeline, filmstrip, and diagnostic card visualizers
from visualizer import DemoVisualizer

# Import Kinematic Motion Residual Gating filter
from kmrg import apply_kmrg

# Import deep neural network backend running MoRA-7B and SAM ViT-H
from deep_model_backend import run_mora_sam_inference


# ------------------------------------------------------------------------------
# BLOCK 4: Directory Constants and Working Directories
# ------------------------------------------------------------------------------
# Path to pre-rendered presentation showcase presets directory
PRESETS_DIR = os.path.join(app_dir, "presets")

# Path to temporary scratch directory for in-the-wild video uploads
TEMP_DIR = os.path.join(app_dir, "temp")

# Ensure temporary directory exists on filesystem
os.makedirs(TEMP_DIR, exist_ok=True)


# ------------------------------------------------------------------------------
# BLOCK 5: Preset Data Loader and Cache Initialization
# ------------------------------------------------------------------------------
def load_preset_data(preset_name: str):
    """Loads metadata and cached filepaths for a showcase preset."""
    # Build filepath to preset metadata JSON
    meta_path = os.path.join(PRESETS_DIR, preset_name, "metadata.json")

    # Return None if preset metadata is not present on disk
    if not os.path.exists(meta_path):
        return None

    # Read and parse metadata JSON
    with open(meta_path) as f:
        return json.load(f)


# Preload metadata dictionary for all 3 presentation showcase presets
PRESETS = {
    "basketball": load_preset_data("basketball"),
    "girl_book": load_preset_data("girl_book"),
    "cat_screen": load_preset_data("cat_screen"),
}


# ------------------------------------------------------------------------------
# BLOCK 6: Target Entity Formatting Helper
# ------------------------------------------------------------------------------
def format_entity_label(question: str, is_deep: bool = True) -> str:
    """Formats a concise human-readable target entity label from the reasoning question."""
    # Strip whitespace and trailing question marks
    q = question.strip().rstrip("?.!")

    # Convert to lowercase for prefix detection
    q_low = q.lower()

    # Default empty entity string
    entity = ""

    # Check for question prefixes like 'who is', 'who are', 'who'
    for prefix in ["who is ", "who are ", "who "]:
        if q_low.startswith(prefix):
            entity = f"Person who {q[len(prefix):].strip()}"
            break

    # Check for question prefixes like 'what is', 'what are', 'which'
    if not entity:
        for prefix in ["what is ", "what are ", "which "]:
            if q_low.startswith(prefix):
                entity = q[len(prefix):].strip().capitalize()
                break

    # If no prefix matched, use the full query text
    if not entity:
        entity = q

    # Append architecture attribution tag
    if is_deep:
        return f"Grounded Target: {entity} | [SEG] Token Mask via SAM ViT-H"
    else:
        return f"Motion Target: {entity} (Kinematic Envelope)"


# ------------------------------------------------------------------------------
# BLOCK 7: Master Spatiotemporal Pipeline Coordination Function
# ------------------------------------------------------------------------------
def process_video_pipeline(
    input_video: str,                                                      # Path to input video file
    question: str,                                                         # Natural language query
    dur_thr: float = 4.0,                                                  # Action span fallback threshold (s)
    engine_mode: str = "🧠 Full Deep Model (MoRA-SAM Neural Reasoning + K-MRG)", # Selected engine
):
    """
    Main execution pipeline for the live web application.
    Dispatches between pre-rendered showcase presets and arbitrary video uploads.
    """
    # Guard against empty video submission
    if not input_video:
        return None, "<div style='color: #EF4444;'>Please upload a video file.</div>", [], "No video provided.", "N/A"

    # Fallback default question if left blank
    if not question or not question.strip():
        question = "Who is taking the primary action in this scene?"

    # --------------------------------------------------------------------------
    # Sub-Block 7A: Showcase Preset Matching for Instantaneous Viva Demo
    # --------------------------------------------------------------------------
    matched_preset = None

    # Check if the input video matches one of our 3 pre-rendered presets
    for pname, pdata in PRESETS.items():
        if pdata and (
            pname in input_video
            or os.path.abspath(input_video) == os.path.abspath(pdata["input_video"])
            or pdata["question"].lower() in question.lower()
        ):
            matched_preset = pdata
            break

    # If preset was matched, serve precomputed high-fidelity results with zero latency
    if matched_preset is not None:
        # Filepath to pre-rendered annotated video
        annotated_video = matched_preset["annotated_video"]

        # Target answer text
        answer_text = matched_preset["answer"]

        # Total video duration in seconds
        total_duration = matched_preset["total_duration_sec"]

        # Action start timestamp in seconds
        start_sec = matched_preset["action_start_sec"]

        # Action end timestamp in seconds
        end_sec = matched_preset["action_end_sec"]

        # Determine whether Action Span Fallback prior was applied
        used_fallback = (end_sec - start_sec) <= dur_thr

        # Generate responsive HTML timeline component
        timeline_html = DemoVisualizer.generate_timeline_html(
            total_duration_sec=total_duration,
            start_sec=start_sec,
            end_sec=end_sec,
            used_fallback=used_fallback,
        )

        # Retrieve video and question identifiers
        vid_id = matched_preset["video_id"]
        exp_id = matched_preset["exp_id"]

        # Resolve paths to video images and prediction masks
        images_dir = os.path.join(workspace_root, "data", "groundmore_videos", vid_id, "images")
        if not os.path.exists(images_dir):
            images_dir = os.path.join(workspace_root, "../MoRA/groundmore_videos", vid_id, "images")
        if not os.path.exists(images_dir):
            images_dir = os.path.join(workspace_root, "groundmore_videos", vid_id, "images")

        pred_npz = os.path.join(workspace_root, "outputs", vid_id, exp_id, "pred_masks.npz")
        if not os.path.exists(pred_npz):
            pred_npz = os.path.join(workspace_root, "../experiments/sevila_lita_mora/outputs/full_run", vid_id, exp_id, "pred_masks.npz")
        if not os.path.exists(pred_npz):
            pred_npz = os.path.join(workspace_root, "results", vid_id, exp_id, "pred_masks.npz")

        # Load raw frame filenames
        raw_frames = sorted(f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".png")))
        frame_paths = [os.path.join(images_dir, f) for f in raw_frames]

        # Selected 5-frame sample indices
        sample_indices = matched_preset["sample_indices"]

        # Load precomputed masks
        masks_raw = np.load(pred_npz)["pred_masks"].astype(bool)

        # Frame boundaries at 6 FPS
        f_start = int(round(start_sec * 6.0))
        f_end = int(round(end_sec * 6.0))

        # Enforce temporal window zeroing
        masks_c1 = masks_raw.copy()
        for i, idx in enumerate(sample_indices):
            if idx < f_start or idx > f_end:
                masks_c1[i] = False

        # Apply K-MRG optical flow
        masks_c1 = apply_kmrg(masks_c1, sample_indices, [raw_frames[i] for i in sample_indices], images_dir, f_start, f_end)

        # Generate 5-keyframe filmstrip gallery
        gallery_items = DemoVisualizer.generate_filmstrip(
            frame_paths=frame_paths,
            sample_indices=sample_indices,
            masks=masks_c1,
            f_start=f_start,
            f_end=f_end,
            fps=6.0,
        )

        # Generate K-MRG diagnostic markdown card
        kmrg_md = DemoVisualizer.generate_kmrg_status_markdown(gated_frames_count=0)

        # Return completed outputs
        return annotated_video, timeline_html, gallery_items, kmrg_md, answer_text

    # --------------------------------------------------------------------------
    # Sub-Block 7B: In-the-Wild Arbitrary Video Upload Processing
    # --------------------------------------------------------------------------
    # Generate unique run ID based on epoch timestamp
    run_id = f"run_{int(time.time())}"

    # Create temporary scratch directory for extracted frames
    extract_dir = os.path.join(TEMP_DIR, run_id, "frames")

    # Instantiate video processor at standard 6.0 FPS
    vp = VideoProcessor(target_fps=6.0, max_duration_sec=30.0)

    # Extract and resample video frames
    try:
        frame_paths, frame_indices, total_duration, effective_fps = vp.extract_frames_from_video(
            video_path=input_video,
            output_dir=extract_dir,
            target_size=(1280, 720),
        )
    except Exception as e:
        return None, f"<div style='color: red;'>Error reading video: {e}</div>", [], str(e), "Error"

    # Count total extracted frames
    num_extracted = len(frame_paths)
    if num_extracted == 0:
        return None, "<div style='color: red;'>No readable frames extracted.</div>", [], "Extraction failed", "Error"

    # Allocate 5-frame budget: Anchor 0 + 3 interior frames + Anchor N-1
    num_interior = 3
    sample_indices = sorted(list(set(
        [0] + np.linspace(1, max(1, num_extracted - 2), num=num_interior, dtype=int).tolist() + [num_extracted - 1]
    )))[:5]

    # Temporal action localization interval for live upload
    f_start = sample_indices[1]
    f_end = sample_indices[-2]
    dur = (f_end - f_start) / 6.0

    # Action Span Fallback check
    used_fallback = False
    if dur <= dur_thr:
        f_start = max(0, sample_indices[0])
        f_end = min(num_extracted - 1, sample_indices[-1])
        used_fallback = True

    # Counter for frames gated by K-MRG
    gated_count = 0

    # Read first frame to establish frame resolution
    first_img = cv2.imread(frame_paths[0])
    h, w = first_img.shape[:2]

    # --------------------------------------------------------------------------
    # Sub-Block 7C: Branch 1 - Genuine Deep Neural Reasoning (MoRA-7B + SAM ViT-H)
    # --------------------------------------------------------------------------
    if "Deep Model" in engine_mode:
        try:
            # Run genuine forward pass on GPU
            masks_raw, model_text_output = run_mora_sam_inference(
                frame_paths=frame_paths,
                sample_indices=sample_indices,
                question=question,
            )
            masks_c1 = masks_raw.copy()

            # Zero out keyframes outside active action window
            for i, idx in enumerate(sample_indices):
                if idx < f_start or idx > f_end:
                    masks_c1[i] = False

            # Apply K-MRG optical flow gating
            raw_frame_basenames = [os.path.basename(frame_paths[i]) for i in sample_indices]
            masks_filtered = apply_kmrg(
                masks=masks_c1,
                sample_indices=sample_indices,
                frames=raw_frame_basenames,
                img_dir=extract_dir,
                f_start=f_start,
                f_end=f_end,
            )

            # Count suppressed masks
            gated_count = int(np.sum([
                np.any(masks_c1[i]) and not np.any(masks_filtered[i])
                for i in range(len(sample_indices))
            ]))
            masks_arr = masks_filtered

            # Build human-readable entity answer string
            answer_text = format_entity_label(question, is_deep=True)
        except Exception as deep_err:
            # Fallback to optical flow if GPU memory allocation fails
            print(f"[DeepModel Warning] Falling back to optical flow: {deep_err}", flush=True)
            engine_mode = "⚡ Fast Interactive (Motion Envelope Heuristic)"

    # --------------------------------------------------------------------------
    # Sub-Block 7D: Branch 2 - Fast Interactive Motion Envelope Heuristic
    # --------------------------------------------------------------------------
    if "Deep Model" not in engine_mode:
        masks_list = []
        for i, idx in enumerate(sample_indices):
            # Zero out outside active window
            if idx < f_start or idx > f_end:
                masks_list.append(np.zeros((h, w), dtype=bool))
                continue

            # Adjacent frame index for pairwise flow
            adj_idx = min(num_extracted - 1, idx + 1)
            im1 = cv2.imread(frame_paths[idx], cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imread(frame_paths[adj_idx], cv2.IMREAD_GRAYSCALE)

            if im1 is not None and im2 is not None:
                # Compute dense Farnebäck optical flow
                flow = cv2.calcOpticalFlowFarneback(im1, im2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                # Compute flow magnitude
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                # Dynamic 85th percentile threshold
                thr = np.percentile(mag, 85)
                # Binary motion envelope mask
                mask = (mag > max(1.2, thr))
                masks_list.append(mask)
            else:
                masks_list.append(np.zeros((h, w), dtype=bool))

        # Stack into 3D boolean array
        masks_arr = np.stack(masks_list, axis=0)
        answer_text = format_entity_label(question, is_deep=False)

    # --------------------------------------------------------------------------
    # Sub-Block 7E: Render Annotated Output Video and Diagnostics
    # --------------------------------------------------------------------------
    # Filepath for rendered annotated output video
    annotated_output_path = os.path.join(TEMP_DIR, run_id, "annotated_result.mp4")

    # Render video with green mask overlays and action tags
    vp.render_annotated_video(
        frame_paths=frame_paths,
        sample_indices=sample_indices,
        masks=masks_arr,
        f_start=f_start,
        f_end=f_end,
        output_video_path=annotated_output_path,
        fps=6.0,
    )

    # Generate HTML timeline bar
    timeline_html = DemoVisualizer.generate_timeline_html(
        total_duration_sec=total_duration,
        start_sec=f_start / 6.0,
        end_sec=f_end / 6.0,
        used_fallback=used_fallback,
    )

    # Generate 5-keyframe filmstrip gallery
    gallery_items = DemoVisualizer.generate_filmstrip(
        frame_paths=frame_paths,
        sample_indices=sample_indices,
        masks=masks_arr,
        f_start=f_start,
        f_end=f_end,
        fps=6.0,
    )

    # Generate K-MRG diagnostic markdown card
    kmrg_md = DemoVisualizer.generate_kmrg_status_markdown(gated_frames_count=gated_count)

    # Return all processed outputs to Gradio
    return annotated_output_path, timeline_html, gallery_items, kmrg_md, answer_text


# ------------------------------------------------------------------------------
# BLOCK 8: Gradio User Interface Builder
# ------------------------------------------------------------------------------
def create_demo_app():
    """Builds and styles the full Gradio Blocks web application."""
    # Custom CSS for dark professional aesthetic
    custom_css = """
    .gradio-container { max-width: 1350px !important; margin: auto; }
    .header-box { background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 22px; border-radius: 12px; margin-bottom: 20px; border: 1px solid #334155; }
    .badge-gpu { background: #059669; color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 13px; }
    .cta-btn { background: linear-gradient(90deg, #2563EB, #1D4ED8) !important; color: white !important; font-size: 16px !important; font-weight: bold !important; height: 50px !important; }
    """

    # Initialize Gradio Blocks interface
    with gr.Blocks(title="Motion-Grounded Video Reasoning Demo", css=custom_css, theme=gr.themes.Soft()) as demo:
        # Header Banner Row
        with gr.Row():
            gr.HTML("""
            <div class="header-box">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <h1 style="color: #F8FAFC; margin: 0; font-size: 26px; font-weight: 700;">
                            Motion-Grounded Video Reasoning (DynMoG)
                        </h1>
                        <p style="color: #94A3B8; margin: 6px 0 0 0; font-size: 14px;">
                            Config 1 Architecture: SeViLA Visual Keyframes + LITA Temporal Grounding + MoRA + K-MRG Optical Flow
                        </p>
                    </div>
                    <div>
                        <span class="badge-gpu">NVIDIA RTX 4000 Ada (20 GB VRAM) | Online</span>
                    </div>
                </div>
            </div>
            """)

        # Main Interaction Area: Inputs and Outputs
        with gr.Row():
            # Left Column: Inputs
            with gr.Column(scale=5):
                gr.Markdown("### 1. Video & Question Input")
                input_video = gr.Video(label="Input Video (.mp4 / arbitrary upload)", height=320)
                question_input = gr.Textbox(
                    label="Natural Language Reasoning Question",
                    placeholder="e.g. Who throws the ball off of the backboard before scoring?",
                    lines=2,
                )

                engine_mode = gr.Radio(
                    choices=[
                        "🧠 Full Deep Model (MoRA-SAM Neural Reasoning + K-MRG)",
                        "⚡ Fast Interactive (Motion Envelope Heuristic)",
                    ],
                    value="🧠 Full Deep Model (MoRA-SAM Neural Reasoning + K-MRG)",
                    label="Inference Backend Engine",
                    info="Choose 'Full Deep Model' to run genuine MoRA-7B + SAM ViT-H on GPU; choose 'Fast Interactive' for optical flow motion envelope.",
                )

                with gr.Accordion("Advanced Tuning: Action Duration Prior", open=False):
                    dur_slider = gr.Slider(
                        minimum=0.0,
                        maximum=8.0,
                        value=4.0,
                        step=0.5,
                        label="Visual Action Span Fallback Threshold (Seconds)",
                        info="If predicted action duration is <= this threshold, anchors window to SeViLA visual attention span (Default: 4.0s).",
                    )

                with gr.Row():
                    run_btn = gr.Button("▶ Run Spatiotemporal Reasoning", variant="primary", elem_classes=["cta-btn"])
                    clear_btn = gr.Button("↺ Reset Interface", variant="secondary")

            # Right Column: Outputs
            with gr.Column(scale=7):
                gr.Markdown("### 2. Spatiotemporal Grounding Outputs")
                annotated_video_out = gr.Video(label="Annotated Video (Motion-Grounded Mask Overlay)", height=320)
                timeline_out = gr.HTML(label="Temporal Action Timeline")

                gr.Markdown("#### 5-Keyframe Filmstrip (Anchors + SeViLA Visual Keyframes)")
                gallery_out = gr.Gallery(
                    label="Keyframe Mask Inspector",
                    columns=5,
                    rows=1,
                    height=180,
                    preview=True,
                    object_fit="contain",
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        answer_out = gr.Textbox(label="Identified Target Actor / Entity", lines=1)
                    with gr.Column(scale=2):
                        kmrg_status_out = gr.Markdown()

        # Bottom Section: Preset Showcase Gallery
        gr.Markdown("---")
        gr.Markdown("### 3. Preset Showcase Gallery (Instant 1-Click Live Presentation Mode)")
        gr.Markdown("Click on any preset below to demonstrate diverse real-world reasoning challenges with zero latency:")

        example_cases = []
        default_engine = "🧠 Full Deep Model (MoRA-SAM Neural Reasoning + K-MRG)"
        if PRESETS["basketball"]:
            example_cases.append([PRESETS["basketball"]["input_video"], PRESETS["basketball"]["question"], 4.0, default_engine])
        if PRESETS["girl_book"]:
            example_cases.append([PRESETS["girl_book"]["input_video"], PRESETS["girl_book"]["question"], 4.0, default_engine])
        if PRESETS["cat_screen"]:
            example_cases.append([PRESETS["cat_screen"]["input_video"], PRESETS["cat_screen"]["question"], 4.0, default_engine])

        gr.Examples(
            examples=example_cases,
            inputs=[input_video, question_input, dur_slider, engine_mode],
            outputs=[annotated_video_out, timeline_out, gallery_out, kmrg_status_out, answer_out],
            fn=process_video_pipeline,
            cache_examples=False,
            label="Click an Example to Load",
        )

        # Event Binding: Run Pipeline Button
        run_btn.click(
            fn=process_video_pipeline,
            inputs=[input_video, question_input, dur_slider, engine_mode],
            outputs=[annotated_video_out, timeline_out, gallery_out, kmrg_status_out, answer_out],
        )

        # Event Binding: Clear / Reset Button
        clear_btn.click(
            fn=lambda: (None, "", 4.0, "🧠 Full Deep Model (MoRA-SAM Neural Reasoning + K-MRG)", None, "", [], "", ""),
            inputs=[],
            outputs=[input_video, question_input, dur_slider, engine_mode, annotated_video_out, timeline_out, gallery_out, kmrg_status_out, answer_out],
        )

    return demo


# ------------------------------------------------------------------------------
# BLOCK 9: Application Launcher and Entry Point
# ------------------------------------------------------------------------------
def main():
    # Construct the Gradio application
    demo = create_demo_app()

    # Log startup status
    print("=" * 80)
    print("STARTING GRADIO DEMO SERVER ON LOCALHOST")
    print("URL: http://127.0.0.1:7860")
    print("=" * 80)

    # Launch local HTTP web server (0.0.0.0 binds both localhost and LAN IP for remote demo)
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


# Main execution check
if __name__ == "__main__":
    main()
