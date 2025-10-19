"""End-to-end storyboard pipeline for Aldar Kose stories."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from dotenv import load_dotenv 
from openai import OpenAI

from storyboard_template import generate_html_storyboard


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("OPENAI_API_KEY is not set. Populate it in your environment or .env file.")

client = OpenAI(api_key=api_key)

# Core style - always included (matches training data aesthetic)
STYLE_SUFFIX = "animated 3D cartoon, simplified features, warm colors, stylized design"

# Aldar Kose visual identifier (based on training captions)
# Model learned to recognize him by these key features
CHARACTER_BASE = "Aldar Kose, young man with topknot hairstyle, orange tunic, brown vest"

NEGATIVE_PROMPT = "photorealistic, realistic, detailed textures, complex geometry, multiple characters, blurry, distorted, low quality"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "trained_model"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "storyboards"

    
def _extract_text_from_response(response) -> str:
    chunks: List[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "output_text":
                text = getattr(content, "text", "")
                if text:
                    chunks.append(text)
    return "".join(chunks).strip()


def _extract_json_payload(text: str):
    trimmed = text.strip()
    if trimmed.startswith("```"):
        start = trimmed.find("[") if "[" in trimmed else trimmed.find("{")
        end = trimmed.rfind("]") if "]" in trimmed else trimmed.rfind("}")
        if start != -1 and end != -1:
            trimmed = trimmed[start : end + 1]
    return json.loads(trimmed)


def extract_scene_narratives(story_text: str) -> Dict[str, str]:
    """Extract narrative text associated with each image slot."""
    paragraphs = [p.strip() for p in story_text.split("\n") if p.strip()]
    slot_to_text: Dict[str, str] = {}
    pattern = re.compile(r"\[IMAGE\s*(\d+)\]", flags=re.IGNORECASE)
    for paragraph in paragraphs:
        cleaned = pattern.sub("", paragraph).strip()
        for match in pattern.finditer(paragraph):
            slot = f"IMAGE {match.group(1)}"
            slot_to_text[slot] = cleaned
    return slot_to_text


def estimate_token_count(text: str) -> int:
    """Rough estimate of CLIP tokens (conservative approximation)."""
    # CLIP tokenizer is roughly 1.3x word count for English text
    return int(len(text.split()) * 1.3)


def enforce_prompt_continuity(prompt_data: List[Dict[str, str]], story_text: str) -> List[Dict[str, str]]:
    """Build final prompts with character identifier + action + style."""
    updated: List[Dict[str, str]] = []
    
    for idx, entry in enumerate(prompt_data, start=1):
        slot = entry.get("slot", f"IMAGE {idx}")
        action_description = entry.get("prompt", "standing confidently").strip()
        
        # Format: Character identifier + Action + Style
        # The character identifier matches training captions so model recognizes Aldar Kose
        final_prompt = f"{CHARACTER_BASE}, {action_description}, {STYLE_SUFFIX}"
        
        # Validate token count
        token_count = estimate_token_count(final_prompt)
        if token_count > 70:
            print(f"  ⚠️  WARNING: {slot} prompt too long (~{token_count} tokens, CLIP max is 77)")
            print(f"      Truncating to fit...")
            # Emergency truncation: shorten action description
            action_words = action_description.split()[:8]
            action_description = " ".join(action_words)
            final_prompt = f"{CHARACTER_BASE}, {action_description}, {STYLE_SUFFIX}"
            print(f"      Truncated to: {final_prompt}")
        
        entry["prompt"] = final_prompt
        entry.setdefault("negative_prompt", NEGATIVE_PROMPT)
        
        updated.append(entry)
    
    return updated


def generate_story_with_placeholders(logline: str, n_scenes: int) -> str:
    prompt = (
        f"You will draft a storyboard for a short film starring the Kazakh folk hero Aldar Kose. "
        f"Produce exactly {n_scenes} consecutive beats. For each beat write a short paragraph (3-4 sentences). "
        f"Embed image placeholders like [IMAGE 1], [IMAGE 2], ... where artwork should appear. "
        f"Ensure the narrative flows logically from scene to scene and references prior beats when relevant. "
        f"Logline: '{logline}'."
    )
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You write cohesive story scenarios. Keep Aldar Kose's appearance consistent."
                        ),
                    }
                ],
            },
            {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
        ],
        temperature=0.7,
        max_output_tokens=900,
    )
    return _extract_text_from_response(response)


def find_image_slots(story_text: str) -> List[str]:
    slots = sorted(set(re.findall(r"\[IMAGE\s*(\d+)\]", story_text, flags=re.IGNORECASE)), key=int)
    return [f"IMAGE {slot}" for slot in slots]


def generate_image_prompts(story_text: str, slots: Iterable[str]) -> List[Dict[str, str]]:
    """Generate CONCISE prompts that fit within CLIP's 77 token limit."""
    slot_string = ", ".join(slots)
    prompt = (
        "Generate SHORT image prompts (MAX 8-12 words each) describing ONLY the scene action. "
        "DO NOT mention character names or appearance - those are added automatically. "
        "Focus on: action/pose, location, props, other characters present. "
        f"Return JSON array with 'slot' and 'prompt' keys for: {slot_string}\n\n"
        f"Story:\n{story_text}\n\n"
        "Example GOOD prompts (action-focused, no character descriptions):\n"
        "- 'talking with angry farmers at marketplace stall'\n"
        "- 'examining rigged scales, merchant watching nervously'\n"
        "- 'revealing trick to crowd, merchant embarrassed'\n"
        "- 'walking away at sunset, happy villagers waving'\n\n"
        "Example BAD prompts (too verbose or includes character names):\n"
        "- 'Aldar Kose enters village market, farmers complain' (don't name character)\n"
        "- 'young man with topknot inspects merchant goods' (no appearance descriptions)"
    )
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Generate minimal action descriptions. 8-12 words. No character names or appearances.",
                    }
                ],
            },
            {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
        ],
        temperature=0.3,
        max_output_tokens=400,
    )
    json_text = _extract_text_from_response(response)
    data = _extract_json_payload(json_text)
    if not isinstance(data, list):
        raise ValueError("Expected JSON array of prompt objects from the model.")
    return data


def load_diffusion_pipeline(model_dir: Path) -> StableDiffusionPipeline:
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory '{model_dir}' not found.")
    model_index = model_dir / "model_index.json"
    if not model_index.exists():
        raise FileNotFoundError(f"No model_index.json inside {model_dir}. Provide a diffusers pipeline directory.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    return pipe


def render_images(
    prompts: List[Dict[str, str]],
    output_dir: Path,
    pipeline: StableDiffusionPipeline,
    steps: int = 70,
    cfg: float = 7.0,
    width: int = 768,
    height: int = 512,
) -> List[Dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pipeline._execution_device if hasattr(pipeline, "_execution_device") else pipeline.device
    results: List[Dict[str, str]] = []
    
    print(f"\n🎨 Rendering {len(prompts)} images...")
    for idx, entry in enumerate(prompts, start=1):
        slot = entry.get("slot", f"IMAGE {idx}")
        full_prompt = entry.get("prompt", "Aldar Kose standing, Kazakh 3D cartoon style")
        negative = entry.get("negative_prompt", NEGATIVE_PROMPT)
        
        # Show token estimate
        token_estimate = estimate_token_count(full_prompt)
        
        print(f"  [{idx}/{len(prompts)}] Generating {slot} (~{token_estimate} tokens)...")
        print(f"      Prompt: {full_prompt}")
        
        generator = torch.Generator(device=device).manual_seed(42 + idx * 11)
        image = pipeline(
            prompt=full_prompt,
            negative_prompt=negative,
            num_inference_steps=steps,
            guidance_scale=cfg,
            width=width,
            height=height,
            generator=generator,
        ).images[0]
        filename = f"frame_{idx:02d}.png"
        image_path = output_dir / filename
        image.save(image_path)
        results.append({"slot": slot, "prompt": full_prompt, "file": image_path.name})
        print(f"    ✓ Saved to {filename}")
    
    return results


def create_storyboard_package(
    logline: str,
    n_scenes: int = 6,
    model_dir: Path = DEFAULT_MODEL_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    inference_steps: int = 70,
    guidance_scale: float = 7.0,
    width: int = 768,
    height: int = 512,
) -> Dict[str, str]:
    print(f"\n{'='*60}")
    print(f"🎬 ALDAR KOSE STORYBOARD GENERATOR")
    print(f"{'='*60}")
    print(f"\n📝 Logline: {logline}")
    print(f"🎞️  Scenes: {n_scenes}")
    print(f"📐 Resolution: {width}x{height}")
    print(f"⚙️  Inference steps: {inference_steps}")
    print(f"🎚️  Guidance scale: {guidance_scale}")
    
    print("\n📚 Step 1: Generating story with placeholders...")
    story_text = generate_story_with_placeholders(logline, n_scenes)
    print("   ✓ Story generated")
    
    print("\n🔍 Step 2: Finding image slots...")
    slots = find_image_slots(story_text)
    if not slots:
        raise ValueError("The generated story did not contain any [IMAGE X] placeholders.")
    print(f"   ✓ Found {len(slots)} image slots")

    print("\n✍️  Step 3: Generating image prompts...")
    prompt_data = generate_image_prompts(story_text, slots)
    prompt_data = enforce_prompt_continuity(prompt_data, story_text)
    print(f"   ✓ Generated {len(prompt_data)} prompts")

    safe_slug = "_".join(logline.lower().split())[:60] or "storyboard"
    package_dir = output_root / safe_slug
    images_dir = package_dir / "images"
    package_dir.mkdir(parents=True, exist_ok=True)

    story_file = package_dir / "story.txt"
    story_file.write_text(story_text, encoding="utf-8")

    prompts_file = package_dir / "prompts.json"
    prompts_file.write_text(json.dumps(prompt_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n🤖 Step 4: Loading diffusion model...")
    pipeline = load_diffusion_pipeline(model_dir)
    print("   ✓ Model loaded")
    
    rendered = render_images(
        prompt_data, 
        images_dir, 
        pipeline, 
        steps=inference_steps,
        cfg=guidance_scale,
        width=width,
        height=height
    )

    print("\n📄 Step 5: Creating professional HTML storyboard...")
    html_path = package_dir / "storyboard.html"
    html_content = generate_html_storyboard(story_text, rendered, logline)
    html_path.write_text(html_content, encoding="utf-8")
    print("   ✓ HTML storyboard created")

    print(f"\n{'='*60}")
    print("✨ STORYBOARD PACKAGE COMPLETE!")
    print(f"{'='*60}")
    print(f"\n📂 Output directory: {package_dir}")
    print(f"🌐 Open in browser: {html_path}")
    print(f"\n{'='*60}\n")

    return {
        "story": str(story_file),
        "prompts": str(prompts_file),
        "html": str(html_path),
        "images_dir": str(images_dir),
    }


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate professional storyboards for Aldar Kose stories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "Aldar Kose tricks a greedy merchant"
  %(prog)s "Aldar helps villagers" --scenes 8 --steps 100
  %(prog)s "Clever trick story" --width 1024 --height 768 --cfg 8.5
        """
    )
    
    parser.add_argument(
        "logline",
        type=str,
        help="Story logline or premise (e.g., 'Aldar Kose tricks a greedy merchant')"
    )
    
    parser.add_argument(
        "-s", "--scenes",
        type=int,
        default=6,
        help="Number of scenes to generate (default: 6)"
    )
    
    parser.add_argument(
        "-m", "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to trained model directory (default: {DEFAULT_MODEL_DIR})"
    )
    
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output root directory (default: {DEFAULT_OUTPUT_ROOT})"
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        default=70,
        help="Number of inference steps for image generation (default: 70, higher = better quality)"
    )
    
    parser.add_argument(
        "--cfg",
        type=float,
        default=7.0,
        help="Guidance scale for image generation (default: 7.0, range: 1-20)"
    )
    
    parser.add_argument(
        "--width",
        type=int,
        default=768,
        help="Image width in pixels (default: 768)"
    )
    
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Image height in pixels (default: 512)"
    )
    
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    
    try:
        package = create_storyboard_package(
            logline=args.logline,
            n_scenes=args.scenes,
            model_dir=args.model_dir,
            output_root=args.output_dir,
            inference_steps=args.steps,
            guidance_scale=args.cfg,
            width=args.width,
            height=args.height,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
