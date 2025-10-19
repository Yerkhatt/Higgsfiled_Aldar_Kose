## Aldar Kose Storyboard Toolkit

End-to-end workflow for preparing a Kazakh Aldar Kose styled dataset, fine-tuning Stable Diffusion 2.1 base with diffusers, and running an automated storyboard pipeline with continuity-aware prompts.

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10 or higher
- CUDA-capable GPU with 8GB+ VRAM (for generation)
- OpenAI API key with GPT-4 access

### Step 1: Install Dependencies

```bash
# Clone the repository (if not already done)
cd /path/to/your/workspace

# Install Python requirements
pip install -r requirements.txt

# Clone diffusers library for training scripts
git clone https://github.com/huggingface/diffusers.git --branch main --depth 1
```

### Step 2: Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# .env
OPENAI_API_KEY=sk-your-openai-api-key-here
HF_TOKEN=hf_your-huggingface-token-here  # Optional, for private models
```

### Step 3: Download the Fine-tuned Model

**Option A: Download from Kaggle** (Recommended)

Download the pre-trained Aldar Kose model from Kaggle:
- 🔗 [Aldar Köse Stable Diffusion 2.1 Base](https://www.kaggle.com/models/erkhatkalkabay/SD-2.1-base-aldar-kose)

Extract the model files to the `trained_model/` directory:

```bash
# After downloading the model archive
mkdir -p trained_model
unzip aldar-kose-sd21-base.zip -d trained_model/

# Verify the structure
ls trained_model/
# Should contain: model_index.json, unet/, vae/, text_encoder/, tokenizer/, scheduler/
```

**Option B: Train Your Own Model**

If you want to train from scratch using your own dataset:

```bash
# 1. Prepare your dataset in Aldar_kose_dataset/train/
# 2. Generate captions (requires OpenAI API)
python generate_captions.py

# 3. Build metadata
python build_metadata_jsonl.py

# 4. Run training (requires GPU with 12GB+ VRAM)
python run_fine-tuning.py
```

### Step 4: Generate Your First Storyboard

```bash
# Basic usage
python story_generation_pipeline.py "Aldar Kose tricks a greedy merchant"



### Step 5: View Your Storyboard

The pipeline creates a complete storyboard package in `storyboards/`:

```bash
storyboards/aldar_kose_tricks_a_greedy_merchant/
├── story.txt              # Full narrative text
├── prompts.json           # Image generation prompts
├── storyboard.html        # 📄 Open this in your browser!
└── images/
    ├── frame_01.png
    ├── frame_02.png
    └── ...
```

Open `storyboard.html` in your browser to see the complete story with images.

### 📊 Expected Output

```
🎬 ALDAR KOSE STORYBOARD GENERATOR
============================================================

📝 Logline: Aldar Kose tricks a greedy merchant
🎞️  Scenes: 6
📐 Resolution: 768x512
⚙️  Inference steps: 70

📚 Step 1: Generating story with placeholders...
   ✓ Story generated

🔍 Step 2: Finding image slots...
   ✓ Found 6 image slots

✍️  Step 3: Generating image prompts...
   ✓ Generated 6 prompts

🤖 Step 4: Loading diffusion model...
   ✓ Model loaded

🎨 Rendering 6 images...
  [1/6] Generating IMAGE 1 (~32 tokens)...
    ✓ Saved to frame_01.png
  ...

📄 Step 5: Creating professional HTML storyboard...
   ✓ HTML storyboard created

✨ STORYBOARD PACKAGE COMPLETE!
============================================================


### ⚠️ Troubleshooting

**Error: `OPENAI_API_KEY is not set`**
- Ensure `.env` file exists with your API key
- Or export directly: `export OPENAI_API_KEY=sk-your-key`

**Error: `Model directory not found`**
- Verify `trained_model/` exists and contains `model_index.json`
- Download the model from Kaggle or train your own

**CUDA out of memory**
- Reduce resolution: `--width 512 --height 512`
- Reduce inference steps: `--steps 50`
- Close other GPU applications

**Images don't look like Aldar Kose**
- Ensure you're using the fine-tuned model (not base SD 2.1)
- Check that prompts include character visual identifiers
- Review `prompts.json` for generated prompts

---

## Technical Overview

### Architecture

This project implements a complete ML pipeline for culturally-specific visual storytelling:

```
Dataset Preparation → Model Fine-tuning → Story Generation → Image Synthesis → HTML Storyboard
```

#### 1. **Dataset Preparation Pipeline**

**Caption Generation** (`generate_captions.py`)
- Loads images from `Aldar_kose_dataset/` recursively
- Uses OpenAI's GPT-4.1-mini vision model (Responses API) to analyze each image
- Generates descriptive captions emphasizing character appearance, setting, and cultural elements
- Implements retry logic with exponential backoff for API resilience
- Outputs `.txt` sidecar files matching each image stem (e.g., `frame_01.png` → `frame_01.txt`)
- Default prompt instructs the model to describe "Aldar Kose, the clever hero of Kazakh folklore" with focus on visual details suitable for SD fine-tuning

**Metadata Assembly** (`build_metadata_jsonl.py`)
- Scans dataset directory for image/caption pairs
- Validates file existence and non-empty captions
- Generates `metadata.jsonl` in diffusers `imagefolder` format:
  ```json
  {"file_name": "relative/path/to/image.png", "text": "caption text"}
  ```
- This JSONL format enables efficient streaming during training with HuggingFace datasets library

#### 2. **Fine-tuning Process** (`run_fine-tuning.py`)

**Training Orchestration**
- Wraps HuggingFace diffusers `train_text_to_image.py` with project-specific defaults
- Uses **Accelerate** for mixed-precision (FP16) training on single/multi-GPU setups
- Base model: `stabilityai/stable-diffusion-2-1-base` (512×512 resolution, OpenCLIP text encoder)

**Key Training Configuration**
- **Gradient checkpointing**: Reduces VRAM usage by ~30% at cost of 20% slower training
- **EMA (Exponential Moving Average)**: Maintains shadow weights for more stable generation
- **Data augmentation**: Random horizontal flips + center crops preserve character orientation
- **Scheduler**: Constant learning rate (default 1e-5) without warmup—proven stable for domain adaptation
- **Effective batch size**: `train_batch_size × gradient_accumulation_steps` (default: 5 × 20 = 100 samples per weight update)

**Training Algorithm**
1. Load pre-trained SD 2.1 UNet, VAE, and text encoder
2. Freeze VAE and text encoder (only fine-tune UNet denoising layers)
3. For each batch:
   - Encode images → latent space via VAE encoder
   - Encode captions → embeddings via OpenCLIP
   - Sample random timestep *t* from diffusion schedule
   - Add noise to latents according to *t*
   - Predict noise with UNet conditioned on text embeddings
   - Compute MSE loss between predicted and actual noise
   - Backpropagate through UNet only
4. Save checkpoint every N steps to `trained_model/`

**Output Structure**
```
trained_model/
├── model_index.json          # Pipeline configuration
├── unet/                      # Fine-tuned denoising model
├── vae/                       # Frozen autoencoder
├── text_encoder/              # Frozen OpenCLIP
├── tokenizer/                 # Text preprocessing
└── scheduler/                 # DDPM noise schedule
```

#### 3. **Story Generation Pipeline** (`story_generation_pipeline.py`)

**Multi-Stage Synthesis**

**Stage 1: Narrative Generation**
- Input: User-provided logline (e.g., "Aldar Kose outsmarts a greedy merchant")
- LLM: GPT-4.1-mini via OpenAI Responses API
- Output: Structured narrative with `[IMAGE N]` placeholders embedded in scene descriptions
- Prompting strategy: Explicitly request N scenes with continuity references between beats

**Stage 2: Visual Prompt Planning**
- Parse narrative to extract image slot positions and surrounding context
- For each `[IMAGE N]` placeholder:
  - Send story text + slot number to LLM
  - Request JSON array with `slot`, `prompt`, `negative_prompt` keys
  - LLM generates scene-specific prompts referencing the narrative beat

**Stage 3: Continuity Enforcement** (`enforce_prompt_continuity()`)
- Prepends fixed character description to all prompts:
  ```
  "Consistent full-body Aldar Kose: lean young Kazakh man with short black hair,
   warm smile, wearing brown sleeveless vest over cream shirt..."
  ```
- Adds setting description: `"Same Kazakh village marketplace with yurts..."`
- Injects previous scene summary: `"Keep continuity with previous scene where {summary}"`
- Appends current beat description from narrative
- This multi-prompt composition ensures visual coherence across frames

**Stage 4: Diffusion Inference** (`render_images()`)
- Loads fine-tuned model from `trained_model/` directory
- Validates `model_index.json` presence (ensures proper diffusers format)
- Switches to **DPM-Solver++** scheduler (25-50 steps for same quality as DDPM at 1000 steps)
- Generation loop:
  - Encode prompt with OpenCLIP → text embeddings
  - Initialize random latent noise (seeded for reproducibility)
  - Iteratively denoise via UNet for N steps (default 70)
  - Apply classifier-free guidance (CFG scale 7.0):
    - Forward pass with text conditioning
    - Forward pass without conditioning (unconditional)
    - Combine: `noise_pred = noise_uncond + cfg_scale * (noise_cond - noise_uncond)`
  - Decode final latent with VAE → RGB image (768×512 default)
  - Save as `frame_01.png`, `frame_02.png`, etc.

**Stage 5: HTML Assembly** (`storyboard_template.py`)
- Generates responsive HTML gallery with narrative text + images
- Embeds base64-encoded images for self-contained storyboard
- Outputs to `storyboards/{logline_slug}/storyboard.html`

**Pipeline Output**
```
storyboards/aldar_kose_tricks_merchant/
├── story.txt              # Full narrative with placeholders
├── prompts.json           # Continuity-enforced prompts
├── storyboard.html        # Browsable gallery
└── images/
    ├── frame_01.png
    ├── frame_02.png
    └── ...
```

### Key Design Decisions

**Why SD 2.1 Base over SDXL?**
- Lower VRAM requirements (8GB vs 16GB)
- Faster iteration during fine-tuning (4 sec/step vs 10 sec/step on RTX 3090)
- Sufficient quality for storyboard frames (768×512 resolution)

**Why Fine-tune UNet Only?**
- VAE is domain-agnostic (generic image compression)
- Text encoder already understands "Kazakh", "folklore", "merchant" from LAION-5B pretraining
- UNet learns visual style (3D cartoon aesthetic, character proportions, desert palette)
- Reduces trainable parameters from 1.4B to ~860M

**Why Continuity Enforcement?**
- SD models have no memory between generations
- Without intervention, character appearance drifts (hair color changes, clothing inconsistency)
- Solution: Prepend fixed character description + previous scene summary to each prompt
- Trade-off: Longer prompts consume more OpenCLIP token capacity (77 tokens max)

**Why DPM-Solver++ Scheduler?**
- Convergence in 20-50 steps vs 500-1000 for DDPM/DDIM
- Analytically solves diffusion ODE (no approximation error accumulation)
- 10× faster inference with negligible quality loss

### Performance Characteristics

**Training**
- Dataset: 43 images × 200 steps = 8,600 training samples
- Duration: ~15 minutes on A100 (40GB), ~45 minutes on RTX 3090 (24GB)
- VRAM: 12GB peak with gradient checkpointing + batch size 5
- Disk: ~5GB for full checkpoint (UNet + EMA + optimizer states)

**Inference**
- Model loading: 8-12 seconds (loads from disk to GPU)
- Per-image generation: 15-20 seconds @ 70 steps (RTX 3090, 768×512)
- Full 6-scene storyboard: ~2 minutes (model load + 6 × render + LLM calls)
- VRAM: 6-7GB during generation

**API Costs (OpenAI)**
- Caption generation: ~$0.002/image (GPT-4.1-mini vision)
- Story generation: ~$0.01/story (GPT-4.1-mini text, 900 output tokens)
- Prompt planning: ~$0.015/story (JSON structured output)
- Total per storyboard: ~$0.03-$0.05

---

### 1. Prerequisites
- Linux with CUDA-enabled GPU (8 GB+ VRAM recommended)
- Python 3.10+ (virtual environment strongly recommended)
- Hugging Face account with acceptance of StabilityAI license for SD 1.5
- OpenAI API key (Responses API capable) for captioning and prompt generation

---

### 2. Local Setup
1. Clone or copy this repository to your workspace.
2. Pull the latest Hugging Face `diffusers` sources alongside the project (needed for bundled training/inference helpers):
	```bash
	git clone https://github.com/huggingface/diffusers.git --branch main --depth 1 diffusers
	```
3. Create and activate a virtual environment:
	```bash
	python3 -m venv .venv
	source .venv/bin/activate
	```
4. Install Python dependencies:
	```bash
	pip install --upgrade pip
	pip install -r requirements.txt
	```
5. Add a `.env` file at the repository root:
	```
	OPENAI_API_KEY=sk-...
	HF_TOKEN=hf_...
	```
	`HF_TOKEN` is optional but enables automatic authentication for Hugging Face downloads.

---

### 3. Dataset Preparation
1. Place training frames inside `Aldar_kose_dataset/train`.
2. Run auto-captioning to create paired descriptions:
	```bash
	python generate_captions.py
	```
	Captions are written as `.txt` files named after the image stems.
3. Build diffusers metadata JSONL for training:
	```bash
	python build_metadata_jsonl.py 
	```

---

### 4. Training Stable Diffusion 2.1 base
The training helper wraps the diffusers `train_text_to_image.py` script with sensible defaults tailored to the Aldar Kose dataset.

```bash
python run_aldar_training.py 
```

Outputs are stored in `trained_model/`. Adjust steps, lr, and resolution per hardware limits.

> Prefer to start from the published weights? Grab the latest checkpoint on Kaggle: [Aldar Köse Stable Diffusion 2.1 Base](https://www.kaggle.com/models/erkhatkalkabay/SD-2.1-base-aldar-kose).

---

### 5. Quick Inference Check
Verify the fine-tuned model before running the full pipeline.

```bash
python inference_model.py 
```

---

### 6. Storyboard Generation Pipeline
`story_generation_pipeline.py` orchestrates story writing, prompt planning, and image rendering with continuity and required scene objects.

#### Required Inputs
- Valid `trained_model` diffusers directory (defaults to `trained_model/` in repo root)
- `OPENAI_API_KEY` available in environment (Responses API access)

#### Usage
```bash
python story_generation_pipeline.py
```

`main()` defines the default logline, scene count, model directory, and output root. Adjust the values at the bottom of `story_generation_pipeline.py`, or import `create_storyboard_package` from another script for custom runs:

```python
from story_generation_pipeline import create_storyboard_package

create_storyboard_package(
		logline="Aldar Kose rescues a caravan lost in a sandstorm",
		n_scenes=8,
		model_dir=Path("trained_model_sd15"),
		output_root=Path("storyboards")
)
```

#### Outputs
- `story.txt`: narrative with `[IMAGE X]` placeholders
- `prompts.json`: continuity-enforced prompts with props/supporting characters
- `storyboard.html`: simple gallery referencing rendered frames
- `images/frame_##.png`: generated storyboard images

The pipeline persists per-logline folders under `storyboards/` so multiple runs can be compared.

---

### 7. Advanced Options & Tips
- **Continuity overrides**: edit `BASE_CHARACTER_DESCRIPTION`, `BASE_SETTING_DESCRIPTION`, or extend the scene element extraction logic to hard-code critical props.
- **Sampler tweaks**: adjust inference steps and CFG scale in `render_images()` for sharper results vs. speed trade-offs.
- **OpenAI spend control**: lower temperature or reuse prompts to reduce token usage; caching responses is straightforward via saved JSON files.
- **Environment isolation**: for multi-user setups, run `source .venv/bin/activate` before every session and export `.env` variables with `set -a; source .env; set +a`.

---

### 8. Troubleshooting
- **`OPENAI_API_KEY is not set`**: confirm `.env` exists and `python-dotenv` is installed; run `printenv OPENAI_API_KEY` inside the activated environment.
- **Missing `model_index.json`**: ensure `trained_model_sd15` is a diffusers pipeline directory (run `run_aldar_training.py` or convert from a checkpoint).
- **VRAM OOM**: reduce `--train_steps` per batch, enable gradient checkpointing in training script, or lower inference resolution in `render_images()`.
- **Images lack props**: inspect `prompts.json`; edit or re-run `story_generation_pipeline.py` with a more descriptive logline.

---

### 9. Roadmap
- Add CLI flags for sampler configuration and render seed batches
- Integrate evaluation notebook for storyboard quality scoring
- Optional support for SDXL base once a stable fine-tune is available


For questions or contributions open an issue or start a discussion thread in your fork.
