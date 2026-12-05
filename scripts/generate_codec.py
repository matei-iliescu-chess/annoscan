import json
from pathlib import Path

from annoscan.notation import load_notation

ROOT = Path(__file__).resolve().parents[1]


def generate_characters(profile: dict) -> list[str]:
    characters = set()

    # Piece notation
    characters.update(profile["pieces"].values())

    # Board coordinates
    characters.update(profile["files"])
    characters.update(profile["ranks"])

    # Shared notation symbols
    for key in ("check", "checkmate", "capture", "draw_offer"):
        characters.update(profile[key])

    # Castling notation
    for castling in profile["castling"]:
        characters.update(castling)

    # Clock separator & digits
    characters.update(profile["clock_separator"])
    characters.update(profile["clock_digits"])

    # Whitespace

    characters.update(profile["whitespace"])

    return sorted(characters)


if __name__ == "__main__":
    profile = load_notation("german")
    characters = generate_characters(profile)

    print("German OCR character inventory:")
    print("".join(characters))
    print(f"\nTotal unique characters: {len(characters)}")

    output = ROOT / "data" / "processed" / "german_codec.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(characters, file, ensure_ascii=False, indent=2)

    print(f"Saved to: {output}")
