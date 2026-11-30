import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


ROOT = Path(__file__).resolve().parents[1]

ENTRIES_DIR = ROOT / "data" / "processed" / "entries"
ANNOTATIONS_FILE = ROOT / "data" / "annotations" / "ground_truth.csv"
OUTPUT_FILE = ROOT / "data" / "annotations" / "trocr_baseline.csv"

MODEL_NAME = "microsoft/trocr-base-handwritten"


def edit_distance(reference: str, prediction: str) -> int:
    """Calculate Levenshtein character edit distance."""
    previous = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]

        for j, pred_char in enumerate(prediction, start=1):
            substitution = previous[j - 1] + (ref_char != pred_char)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            current.append(min(substitution, insertion, deletion))

        previous = current

    return previous[-1]


def load_annotations():
    with ANNOTATIONS_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("The ground-truth CSV is empty.")

    missing = [
        row["filename"]
        for row in rows
        if not row.get("ground_truth", "").strip()
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} entries have no ground truth: "
            + ", ".join(missing)
        )

    return rows


def main():
    annotations = load_annotations()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_NAME}")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    results = []

    for index, row in enumerate(annotations, start=1):
        filename = row["filename"]
        ground_truth = row["ground_truth"].strip()
        image_path = ENTRIES_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        pixel_values = processor(
            image,
            return_tensors="pt"
        ).pixel_values.to(device)

        with torch.inference_mode():
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=32
            )

        prediction = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()

        errors = edit_distance(ground_truth, prediction)
        cer = errors / len(ground_truth) if ground_truth else 0.0

        results.append({
            "filename": filename,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "exact_match": prediction == ground_truth,
            "char_errors": errors,
            "cer": cer,
            "notes": row.get("notes", ""),
        })

        print(
            f"[{index:02}/{len(annotations)}] "
            f"{filename}: {prediction!r} "
            f"({'OK' if prediction == ground_truth else 'WRONG'})"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "ground_truth",
                "prediction",
                "exact_match",
                "char_errors",
                "cer",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n--- TrOCR Baseline Results ---")

    total = len(results)
    correct = sum(result["exact_match"] for result in results)
    total_errors = sum(result["char_errors"] for result in results)
    total_chars = sum(len(result["ground_truth"]) for result in results)

    print(f"Total entries: {total}")
    print(f"Exact matches: {correct}/{total}")
    print(f"Exact-match accuracy: {correct / total:.1%}")
    print(
        f"Character error rate: "
        f"{total_errors / total_chars:.1%}"
    )

    for side in ("white", "black"):
        subset = [
            result for result in results
            if f"_{side}.png" in result["filename"].lower()
        ]

        if subset:
            side_correct = sum(
                result["exact_match"] for result in subset
            )

            print(
                f"{side.capitalize()} accuracy: "
                f"{side_correct}/{len(subset)} "
                f"({side_correct / len(subset):.1%})"
            )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
