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