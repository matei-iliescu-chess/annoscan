import sys
from pathlib import Path

import cv2

# Make the src/ directory available for imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from annoscan.image_processing import (
    load_image,
    convert_to_grayscale,
    binarize_image,
    save_image,
    split_into_detected_rows,
    split_row_into_entries
)

from annoscan.visualization import create_contact_sheet

def main():
    input_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "ooe-1-klasse-2026-27-round-5.jpeg"
    )

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load original image
    image = load_image(input_path)

    print(f"Original dimensions: {image.shape[1]} x {image.shape[0]}")

    # 2. Convert to grayscale
    grayscale = convert_to_grayscale(image)

    save_image(
        grayscale,
        output_dir / "scoresheet_grayscale.png",
    )

    # 3. Extract the move table
    x1, y1 = 85, 350
    x2, y2 = 1140, 1595

    move_table = grayscale[y1:y2, x1:x2]

    # Split the move table into two panels
    height, width = move_table.shape

    left_panel = move_table[:, :width // 2]
    right_panel = move_table[:, width // 2:]

    save_image(
        left_panel,
        output_dir / "scoresheet_left_panel.png",   
        )

    save_image(
        right_panel,
        output_dir / "scoresheet_right_panel.png",
    )

    # Define table boundaries within each panel
    panel_boundaries = {
        "left": (50, 1205),
        "right": (40, 1205),
    }

    # Split both panels into individual rows and player entries
    entries_dir = output_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)

    for panel_name, panel in [
        ("left", left_panel),
        ("right", right_panel),
    ]:
        y_start, y_end = panel_boundaries[panel_name]
        table = panel[y_start:y_end, :]

        rows = split_into_detected_rows(table, 20)

        for index, row in enumerate(rows, start=1):
            save_image(
                row,
                output_dir / "rows" / f"{panel_name}_{index:02d}.png",
            )

            white_entry, black_entry = split_row_into_entries(
                row,
                panel_name,
            )

            move_number = index if panel_name == "left" else index + 20

            save_image(
                white_entry,
                entries_dir / f"{move_number:02d}_white.png",
            )

            save_image(
                black_entry,
                entries_dir / f"{move_number:02d}_black.png",
            )

    print("Extracted 40 rows and 80 player entries.")

    save_image(
        move_table,
        output_dir / "scoresheet_move_table.png",
    )

    # Generate a contact sheet of all extracted rows
    rows_dir = output_dir / "rows"

    row_images = sorted(rows_dir.glob("*.png"))

    create_contact_sheet(
        image_paths=row_images,
        output_path=str(output_dir / "contact_sheet.png"),
        columns=2,
    )

    print("Contact sheet generated!")

    # 4. Apply Otsu thresholding
    otsu = binarize_image(grayscale)

    save_image(
        otsu,
        output_dir / "scoresheet_otsu.png",
    )

    # 5. Apply adaptive thresholding
    adaptive = cv2.adaptiveThreshold(
        grayscale,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    save_image(
        adaptive,
        output_dir / "scoresheet_adaptive.png",
    )

    print("Processing complete!")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()