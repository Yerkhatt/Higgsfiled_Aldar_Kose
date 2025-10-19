import os
import subprocess
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # pragma: no cover
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCRIPT_PATH = REPO_ROOT / "train_text_to_image.py"
FALLBACK_SCRIPT_PATHS = [
    DEFAULT_SCRIPT_PATH,
    REPO_ROOT / "diffusers" / "examples" / "text_to_image" / "train_text_to_image.py",
]
DEFAULT_MODEL = "stabilityai/stable-diffusion-2-1-base"
DEFAULT_DATA_DIR = REPO_ROOT / "Aldar_kose_dataset"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "trained_model"
DEFAULT_BATCH_SIZE = 5
DEFAULT_ACCUM_STEPS = 20
DEFAULT_MAX_STEPS = 200
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_RESOLUTION = 768


def main() -> None:
    if load_dotenv is not None:
        load_dotenv()

    custom_script = os.getenv("TRAIN_SCRIPT")
    if custom_script:
        script_path = Path(custom_script)
    else:
        script_path = next((path for path in FALLBACK_SCRIPT_PATHS if path.exists()), None)

    if script_path is None:
        raise SystemExit(
            "Training script not found. Set TRAIN_SCRIPT to the correct path or place train_text_to_image.py "
            "in the project root."
        )

    model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL)
    data_dir = Path(os.getenv("TRAIN_DATA_DIR", str(DEFAULT_DATA_DIR)))
    if not data_dir.exists():
        raise SystemExit(f"Training data directory '{data_dir}' does not exist.")

    output_dir = Path(os.getenv("OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(os.getenv("TRAIN_BATCH_SIZE", DEFAULT_BATCH_SIZE))
    accum_steps = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", DEFAULT_ACCUM_STEPS))
    max_steps = int(os.getenv("MAX_TRAIN_STEPS", DEFAULT_MAX_STEPS))
    learning_rate = float(os.getenv("LEARNING_RATE", DEFAULT_LEARNING_RATE))
    resolution = int(os.getenv("RESOLUTION", DEFAULT_RESOLUTION))

    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--mixed_precision=fp16",
        str(script_path),
        f"--pretrained_model_name_or_path={model_name}",
        f"--train_data_dir={data_dir}",
        "--caption_column=text",
        "--image_column=image",
        "--use_ema",
        f"--resolution={resolution}",
        "--center_crop",
        "--random_flip",
        f"--train_batch_size={batch_size}",
        f"--gradient_accumulation_steps={accum_steps}",
        "--gradient_checkpointing",
        f"--max_train_steps={max_steps}",
        f"--learning_rate={learning_rate}",
        "--max_grad_norm=1",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        f"--output_dir={output_dir}",
    ]

    print("Running:")
    print(" ".join(str(arg) for arg in command))

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
