import argparse
import base64
import os
import sys
import time
from pathlib import Path
import mimetypes

try:
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from openai import OpenAI  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "The openai package is required. Install it with 'pip install openai'."
    ) from exc

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_MODEL = "gpt-4.1-mini"
# Adjust this path if you prefer a baked-in default without passing CLI args.
DEFAULT_DATA_DIR = Path("Aldar_kose_dataset")


def load_api_key() -> str:
    if load_dotenv is not None:
        load_dotenv()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set. Add it to your environment or .env file.")
    return key


def encode_image(image_path: Path) -> str:
    with image_path.open("rb") as handle:
        return base64.b64encode(handle.read()).decode("utf-8")


def generate_caption(client: OpenAI, image_path: Path, prompt: str, model: str, max_retries: int, retry_delay: float) -> str:
    encoded = encode_image(image_path)
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if not mime_type:
        mime_type = "image/png"
    data_url = f"data:{mime_type};base64,{encoded}"
    attempt = 0
    while True:
        attempt += 1
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    }
                ],
            )
            outputs = response.output or []
            text_chunks: list[str] = []
            for item in outputs:
                contents = getattr(item, "content", []) or []
                for content in contents:
                    content_type = getattr(content, "type", None)
                    if content_type == "output_text":
                        text = getattr(content, "text", "")
                        if text:
                            text_chunks.append(str(text))
            caption = " ".join(chunk.strip() for chunk in text_chunks if chunk.strip()).strip()
            if not caption:
                raise RuntimeError("Empty caption returned by the model.")
            return caption
        except Exception as err:  # pragma: no cover - network errors
            if attempt >= max_retries:
                raise RuntimeError(f"Failed to caption {image_path} after {max_retries} attempts: {err}") from err
            time.sleep(retry_delay)


def write_caption(caption_path: Path, caption: str, overwrite: bool) -> None:
    if caption_path.exists() and not overwrite:
        return
    caption_path.write_text(caption + "\n", encoding="utf-8")


def find_images(root: Path) -> list[Path]:
    images: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            images.append(path)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate image captions with the OpenAI API.")
    parser.add_argument("data_dir", nargs="?", type=Path, help="Directory containing images to caption.")
    parser.add_argument(
        "--caption-extension",
        default=".txt",
        help="Extension to use for caption files (default: .txt).",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "You are describing illustrations of Aldar Kose, the clever hero of Kazakh folklore. "
            "Write a concise, vivid prompt that captures Aldar Kose's appearance, attire, setting, "
            "and mood so it can be used for Stable Diffusion fine-tuning."
        ),
        help="Prompt sent to the vision model.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI vision-capable model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing caption files.")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum number of retries per image on API failure.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=3.0,
        help="Seconds to wait between retries.",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        data_dir = args.data_dir
    else:
        env_dir = os.getenv("CAPTION_DATA_DIR")
        if env_dir:
            data_dir = Path(env_dir)
        else:
            data_dir = DEFAULT_DATA_DIR

    if not data_dir.exists() or not data_dir.is_dir():
        raise SystemExit(f"Data directory '{data_dir}' does not exist or is not a directory."
                         " Provide it as an argument, set CAPTION_DATA_DIR, or update DEFAULT_DATA_DIR.")

    caption_extension = args.caption_extension
    if not caption_extension.startswith("."):
        caption_extension = "." + caption_extension

    api_key = load_api_key()
    client = OpenAI(api_key=api_key)

    images = find_images(data_dir)
    if not images:
        raise SystemExit(f"No images found under {data_dir} (searched extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}).")

    total = len(images)
    print(f"Found {total} images. Generating captions using model '{args.model}'.")

    for idx, image_path in enumerate(sorted(images), start=1):
        caption_path = image_path.with_suffix(caption_extension)
        if caption_path.exists() and not args.overwrite:
            print(f"[{idx}/{total}] Skipping {image_path} (caption already exists).")
            continue
        try:
            caption = generate_caption(
                client=client,
                image_path=image_path,
                prompt=args.prompt,
                model=args.model,
                max_retries=args.max_retries,
                retry_delay=args.retry_delay,
            )
        except Exception as err:  # pragma: no cover
            print(f"[{idx}/{total}] Failed to caption {image_path}: {err}", file=sys.stderr)
            continue
        write_caption(caption_path, caption, overwrite=True)
        print(f"[{idx}/{total}] Caption saved to {caption_path}.")


if __name__ == "__main__":
    main()
