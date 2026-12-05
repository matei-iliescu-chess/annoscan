import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTATION_DIR = ROOT / "config" / "notation"


def load_notation(language: str) -> dict:
    profile_path = NOTATION_DIR / f"{language}.json"

    if not profile_path.exists():
        raise FileNotFoundError(
            f"Notation profile not found: {language}"
        )

    with profile_path.open("r", encoding="utf-8") as file:
        return json.load(file)