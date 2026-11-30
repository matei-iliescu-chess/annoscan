from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageFilter
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


MODEL_NAME = "microsoft/trocr-base-handwritten"

ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "data" / "processed" / "entries" / "01_white.png"
OUTPUT_DIR = ROOT / "data" / "processed" / "trocr_experiments"

GROUND_TRUTH = "Sf3"


def prepare_variants(image: Image.Image) -> dict[str, Image.Image]:
    # A: Original image
    original = image.copy()

    # B: Upscaled image with improved contrast and sharpness
    upscaled = image.resize(
        (image.width * 3, image.height * 3),
        Image.Resampling.LANCZOS,
    )
    upscaled = ImageEnhance.Contrast(upscaled).enhance(1.4)
    upscaled = ImageEnhance.Sharpness(upscaled).enhance(2.0)

    # C: Remove the top border, then upscale
    cropped = image.crop((0, 6, image.width, image.height - 3))
    cropped = cropped.resize(
        (cropped.width * 3, cropped.height * 3),
        Image.Resampling.LANCZOS,
    )
    cropped = ImageEnhance.Contrast(cropped).enhance(1.4)
    cropped = ImageEnhance.Sharpness(cropped).enhance(2.0)

    return {
        "A_original": original,
        "B_upscaled": upscaled,
        "C_border_removed": cropped,
    }


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    image = Image.open(IMAGE_PATH).convert("RGB")
    variants = prepare_variants(image)

    print(f"\nGround truth: {GROUND_TRUTH}\n")

    for name, variant in variants.items():
        variant.save(OUTPUT_DIR / f"{name}.png")

        pixel_values = processor(
            images=variant,
            return_tensors="pt",
        ).pixel_values.to(device)

        with torch.inference_mode():
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=32,
                num_beams=4,
            )

        prediction = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

        print(f"{name}: {prediction!r}")

    print(f"\nImages saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
