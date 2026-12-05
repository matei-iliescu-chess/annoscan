import json
from pathlib import Path

NOTATION_DIR = Path(__file__).resolve().parent / "config" / "notation"

def load_notation(language: str) -> dict:
    standard_path = NOTATION_DIR / "standard.json"
    language_path = NOTATION_DIR / f"{language}.json"

    if not language_path.exists():
        raise FileNotFoundError(
            f"Notation profile not found: {language}"
        )

    with standard_path.open("r", encoding="utf-8") as file:
        standard = json.load(file)

    with language_path.open("r", encoding="utf-8") as file:
        specific = json.load(file)

    return {**standard, **specific}
