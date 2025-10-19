import argparse
import json
import os
from pathlib import Path

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_DATA_DIR = Path("Aldar_kose_dataset")


def iter_image_caption_pairs(root: Path, caption_extension: str):
    for image_path in root.rglob("*"):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        caption_path = image_path.with_suffix(caption_extension)
        if not caption_path.exists():
            continue
        caption = caption_path.read_text(encoding="utf-8").strip()
        if not caption:
            continue
        yield image_path, caption


def main() -> None:
    parser = argparse.ArgumentParser("Create metadata.jsonl for diffusers imagefolder datasets")
    parser.add_argument("data_dir", nargs="?", type=Path, help="Dataset directory containing images and caption files.")
    parser.add_argument(
        "--caption-extension",
        default=".txt",
        help="Extension used for caption sidecar files (default: .txt).",
    )
    parser.add_argument(
        "--metadata-name",
        default="metadata.jsonl",
        help="Name of the metadata file to generate (default: metadata.jsonl).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing metadata file instead of appending.",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        data_dir = args.data_dir
    else:
        env_dir = os.getenv("METADATA_DATA_DIR")
        if env_dir:
            data_dir = Path(env_dir)
        else:
            data_dir = DEFAULT_DATA_DIR

    if not data_dir.exists() or not data_dir.is_dir():
        raise SystemExit(
            f"Dataset directory '{data_dir}' does not exist or is not a directory."
            " Provide it as an argument, set METADATA_DATA_DIR, or update DEFAULT_DATA_DIR."
        )

    caption_extension = args.caption_extension
    if not caption_extension.startswith("."):
        caption_extension = "." + caption_extension

    metadata_path = data_dir / args.metadata_name
    if metadata_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{metadata_path} already exists. Use --overwrite to rebuild it or choose a different --metadata-name."
        )

    pairs = list(iter_image_caption_pairs(data_dir, caption_extension))
    if not pairs:
        raise SystemExit(
            f"No image/caption pairs found under {data_dir}. Ensure caption files with extension '{caption_extension}' exist."
        )

    with metadata_path.open("w", encoding="utf-8") as handle:
        for image_path, caption in pairs:
            relative_path = image_path.relative_to(data_dir)
            record = {"file_name": str(relative_path), "text": caption}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} entries to {metadata_path}")


if __name__ == "__main__":
    main()
