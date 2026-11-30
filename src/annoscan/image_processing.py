from pathlib import Path

import cv2
import numpy as np

def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""
    if image.ndim == 2:
        return image

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a grayscale or 3-channel BGR image.")

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def binarize_image(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale image into a black-and-white image."""
    if image.ndim != 2:
        raise ValueError("Binarization requires a grayscale image.")

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return binary


def save_image(image: np.ndarray, output_path: str | Path) -> None:
    """Save an image to disk, creating its parent directory if necessary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise OSError(f"Could not save image: {output_path}")

def split_into_rows(
    image: np.ndarray,
    number_of_rows: int,
) -> list[np.ndarray]:
    """Split an image into approximately equal-height rows."""
    height = image.shape[0]
    boundaries = np.linspace(
        0, height, number_of_rows + 1, dtype=int
    )

    return [
        image[boundaries[i]:boundaries[i + 1], :]
        for i in range(number_of_rows)
    ]


def detect_horizontal_boundaries(
    image: np.ndarray,
    expected_rows: int = 20,
) -> list[int]:
    """
    Detect horizontal table borders and return their y-coordinates.

    Expects a grayscale image containing one scoresheet panel.
    """
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    height, width = image.shape

    # Convert dark printed lines into white foreground pixels.
    binary = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )

    # Keep long horizontal structures while suppressing handwriting.
    kernel_width = max(25, width // 3)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, 1),
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )

    # Count detected horizontal pixels in each image row.
    projection = np.count_nonzero(horizontal_lines, axis=1)

    # Smooth the projection to merge thick or slightly irregular borders.
    projection = cv2.blur(
        projection.astype(np.float32).reshape(-1, 1),
        (1, 5),
    ).flatten()

    threshold = width * 0.20
    active = projection > threshold

    # Group consecutive active rows into individual border candidates.
    candidates = []
    start = None

    for y, is_active in enumerate(active):
        if is_active and start is None:
            start = y
        elif not is_active and start is not None:
            end = y - 1
            candidates.append((start + end) // 2)
            start = None

    if start is not None:
        candidates.append((start + height - 1) // 2)

    expected_boundaries = expected_rows + 1

    if len(candidates) != expected_boundaries:
        raise ValueError(
            f"Expected {expected_boundaries} horizontal borders, "
            f"but detected {len(candidates)}: {candidates}"
        )

    return candidates


def split_into_detected_rows(
    image: np.ndarray,
    expected_rows: int = 20,
) -> list[np.ndarray]:
    """Split a panel using its detected horizontal borders."""
    boundaries = detect_horizontal_boundaries(image, expected_rows)

    return [
        image[boundaries[i]:boundaries[i + 1], :]
        for i in range(expected_rows)
    ]

def split_row_into_entries(
    row: np.ndarray,
    panel_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract White's and Black's entries from a scoresheet row."""

    width = row.shape[1]

    # Approximate horizontal boundaries for each panel
    boundaries = {
        "left": (0.17, 0.54, 0.54, 0.92),
        "right": (0.12, 0.50, 0.50, 0.90),
    }

    white_start, white_end, black_start, black_end = boundaries[panel_name]

    white_entry = row[
        :,
        round(width * white_start):round(width * white_end),
    ]

    black_entry = row[
        :,
        round(width * black_start):round(width * black_end),
    ]

    return white_entry, black_entry