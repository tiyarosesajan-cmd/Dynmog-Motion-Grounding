# Motion-Grounded Video Reasoning: Live Demo UI
**Interactive Presentation Web Application for Config 1 (SeViLA + LITA + MoRA + K-MRG)**

---

## 1. Quick Launch (One Command)

From the repository root:
```bash
bash 05_interactive_demo_ui/run_demo.sh
```
Open your web browser and navigate to:
👉 **`http://127.0.0.1:7860`**

---

## 2. Interface Features & Modes

### Mode A: 1-Click Preset Showcase Gallery (Zero Latency)
At the bottom of the interface, click any of the 3 pre-loaded real-world scenarios:
1. **Basketball Skills (Sports Action)**: *"Who uses the basketball to show his great sports skills?"*
2. **Door Opening (Social Interaction)**: *"Who opens the door to let the little girl inside?"*
3. **Fast Layup (Dynamic Sports)**: *"Who accelerates past the man in grey and scores a layup?"*

*Result*: Loads the input video, natural language question, action interval timeline, 5-keyframe filmstrip with green mask overlays, and target entity answer **instantaneously (0.1s)**. Perfect for walking your professors through the demo without waiting for inference.

---

### Mode B: Live In-the-Wild Video Upload
1. Drag and drop any `.mp4`, `.mov`, or `.avi` video into the **Input Video** box.
2. Type any natural language reasoning question in the **Question Prompt** box.
3. Select your **Inference Backend Engine**:
   * **🧠 Full Deep Model (MoRA-SAM + K-MRG) [Default]**: Runs the actual deep neural networks (MoRA-7B + SAM ViT-H) on the local RTX 4000 Ada GPU to generate high-resolution segmentations and reasoning tokens (~5s warm).
   * **⚡ Fast Interactive (Motion Envelope Heuristic)**: Runs instantaneous Farneback optical flow motion envelopes (~2-3s).
4. Click **▶ Run Spatiotemporal Reasoning**.

*Result*: The pipeline extracts frames, selects keyframes, executes the chosen neural or optical-flow engine, applies K-MRG optical flow motion gating, and renders an annotated video with glowing green masks tracking the moving target.

---

## 3. The Interactive Innovation Slider

Under **Advanced Tuning**, you will find the **Visual Action Span Fallback Threshold**:
* **At 4.0s (Default / Our Innovation)**: Demonstrates our breakthrough that pushed the score past 60% by rescuing under-segmented temporal windows using visual attention keyframes.
* **At 0.0s (Disabled)**: Demonstrates what happens when the baseline language model collapses the window, showing how valid frames get cut off without our innovation.

---

## 4. Directory Structure

```
demo_ui/
├── app.py                      # Main Gradio dashboard web app
├── video_processor.py          # Video ingestion, FPS resampling, and overlay compositor
├── visualizer.py               # Timeline HTML badge & keyframe filmstrip generators
├── prepare_presets.py          # Script to regenerate showcase presets
├── run_demo.sh                 # One-click startup script
├── README.md                   # This instruction guide
├── presets/                    # Pre-computed showcase clips (instant zero-lag demo)
│   ├── basketball/             # Video 1: Basketball Skills
│   ├── door_open/              # Video 2: Door Opening
│   └── fast_layup/             # Video 3: Fast Layup Score
└── temp/                       # Scratch storage for live uploaded video processing
```

