
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from annoscan.image_processing import (
    load_image,
    convert_to_grayscale,
    save_image,
)

from annoscan.grid_detection import (
    detect_grid_lines,
    calculate_projection_profiles,
    find_line_positions,
    fit_horizontal_lines,
    fit_vertical_lines,
    draw_fitted_grid,
    calculate_intersections,
    draw_intersections,
)


def main():
    input_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "scoresheet_move_table.png"
    )

    output_dir = PROJECT_ROOT / "data" / "processed" / "grid_detection"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load image and detect printed grid structures.
    image = convert_to_grayscale(load_image(input_path))

    binary, horizontal, vertical = detect_grid_lines(image)

    # 2. Calculate projection profiles.
    horizontal_profile, vertical_profile = calculate_projection_profiles(
        horizontal,
        vertical,
    )

    # 3. Find candidate line positions.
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

    # 4. Fit the detected lines.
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

    intersection_overlay = draw_intersections(
        image,
        intersections,
    )

    save_image(
        intersection_overlay,
        output_dir / "intersections.png",
    )

    print(f"\nCalculated intersections: {sum(map(len, intersections))}")
    
    # 5. Generate the fitted grid overlay.
    fitted_grid = draw_fitted_grid(
        image,
        horizontal_lines,
        vertical_lines,
    )

    save_image(fitted_grid, output_dir / "fitted_grid_overlay.png")

    # Save intermediate detection results.
    save_image(binary, output_dir / "binary.png")
    save_image(horizontal, output_dir / "horizontal_lines.png")
    save_image(vertical, output_dir / "vertical_lines.png")

    # 6. Print diagnostics.
    vertical_threshold = vertical_profile.max() * 0.35

    print(f"Image dimensions: {image.shape[1]} x {image.shape[0]}")

    print(f"\nHorizontal lines detected: {len(horizontal_positions)}")
    print(horizontal_positions)

    print(f"\nVertical lines detected: {len(vertical_positions)}")
    print(vertical_positions)

    print(f"\nMaximum vertical profile: {vertical_profile.max()}")
    print(f"Vertical detection threshold: {vertical_threshold:.1f}")
    print(f"Signal at x=595: {vertical_profile[595]}")

    print("\nFitted vertical lines:")
    for index, (slope, intercept) in enumerate(vertical_lines, start=1):
        print(
            f"{index:02d}: slope={slope:.5f}, "
            f"intercept={intercept:.2f}"
        )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
