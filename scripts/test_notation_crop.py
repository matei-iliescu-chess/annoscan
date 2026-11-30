from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

source = ROOT / "data/processed/entries/05_white.png"
output_dir = ROOT / "data/processed/notation_only"

output_dir.mkdir(parents=True, exist_ok=True)

image = Image.open(source)

# (left, top, right, bottom)
notation = image.crop((10, 0, 140, 57))

output = output_dir / "05_white.png"
notation.save(output)

print(f"Original dimensions: {image.size}")
print(f"Notation dimensions: {notation.size}")
print(f"Saved to: {output}")
