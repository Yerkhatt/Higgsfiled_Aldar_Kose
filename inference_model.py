import torch
from diffusers import StableDiffusionPipeline


def main() -> None:
	model_dir = "trained_model"
	prompt = "Aldar Kose smiling heroically"
	output_path = "generated_aldar.png"
	steps = 50
	cfg = 7.0
	negative_prompt = "blurry, low quality"

	dtype = torch.float16 if torch.cuda.is_available() else torch.float32
	pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=dtype)
	pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
	generator = torch.Generator(device=pipe.device).manual_seed(42)

	image = pipe(
		prompt=prompt,
		negative_prompt=negative_prompt,
		num_inference_steps=steps,
		guidance_scale=cfg,
		generator=generator,
	).images[0]
	image.save(output_path)
	print(f"Saved {output_path}")


if __name__ == "__main__":
	main()