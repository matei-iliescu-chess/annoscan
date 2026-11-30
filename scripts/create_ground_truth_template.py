import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRIES_DIR = ROOT / "data" / "processed" / "entries"
OUTPUT_DIR = ROOT / "data" / "annotations"
OUTPUT_FILE = OUTPUT_DIR / "ground_truth.csv"


def main() -> None:
    images = sorted(
        ENTRIES_DIR.glob("*.png"),
        key=lambda path: (
            int(path.stem.split("_")[0]),
            path.stem.split("_")[1],
        ),
    )

    if not images:
        raise FileNotFoundError(f"No PNG images found in {ENTRIES_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["filename", "ground_truth", "notes"],
        )
        writer.writeheader()

        for image in images:
            writer.writerow({
                "filename": image.name,
                "ground_truth": "",
                "notes": "",
            })

    print(f"Created: {OUTPUT_FILE}")
    print(f"Entries: {len(images)}")


if __name__ == "__main__":
    main()
