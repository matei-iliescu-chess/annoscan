import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from annoscan.image_processing import load_image, convert_to_grayscale, save_image

from annoscan.grid_detection import (
    detect_grid_lines,
    calculate_projection_profiles,
    find_line_positions,
    fit_horizontal_lines,
    fit_vertical_lines,
    calculate_intersections,
    extract_cell,
)


def main():
    input_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "scoresheet_move_table.png"
    )

    output_dir = PROJECT_ROOT / "data" / "processed" / "entries"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = convert_to_grayscale(load_image(input_path))

    # Detect and fit the grid.
    binary, horizontal, vertical = detect_grid_lines(image)

    horizontal_profile, vertical_profile = calculate_projection_profiles(
        horizontal,
        vertical,
    )

    horizontal_positions = find_line_positions(
        horizontal_profile,
        threshold_ratio=0.05,
        max_gap=8,
    )

    vertical_positions = find_line_positions(
        vertical_profile,
        threshold_ratio=0.25,
        max_gap=8,
    )

    horizontal_lines = fit_horizontal_lines(
        horizontal,
        horizontal_positions,
    )

    vertical_lines = fit_vertical_lines(
        vertical,
        vertical_positions,
    )

    intersections = calculate_intersections(
        horizontal_lines,
        vertical_lines,
    )

    # The six meaningful column intervals.
    # The interval between columns 3 and 4 is the central gutter.
    columns = [
        (0, "move_number", (120, 120)),
        (1, "white", (400, 120)),
        (2, "black", (400, 120)),
        (4, "move_number", (120, 120)),
        (5, "white", (400, 120)),
        (6, "black", (400, 120)),
    ]

    extracted_count = 0

    for row_index in range(len(horizontal_lines) - 1):
        # Convert the two panels' row indices into chess move numbers.
        for column_index, label, output_size in columns:
            if column_index < 4:
                move_number = row_index + 1
            else:
                move_number = row_index + 21

            left_top = intersections[row_index][column_index]
            right_top = intersections[row_index][column_index + 1]
            right_bottom = intersections[row_index + 1][column_index + 1]
            left_bottom = intersections[row_index + 1][column_index]

            corners = [
                left_top,
                right_top,
                right_bottom,
                left_bottom,
            ]

            cell = extract_cell(
                image,
                corners,
                output_size,
            )

            filename = f"{move_number:02d}_{label}.png"
            save_image(cell, output_dir / filename)

            extracted_count += 1

    print(f"Extracted {extracted_count} cells.")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()