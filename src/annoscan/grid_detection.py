
import cv2
import numpy as np


def detect_grid_lines(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect horizontal and vertical printed lines in a grayscale image.

    Returns:
        binary: thresholded image
        horizontal_lines: detected horizontal structures
        vertical_lines: detected vertical structures
    """
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    height, width = image.shape

    # Convert printed dark lines into white foreground pixels.
    binary = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )

    # Horizontal structures: long relative to the image width.
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(15, width // 30), 1),
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )

    # Vertical structures: require a long, continuous vertical feature.
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(50, height // 5)),
    )

    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel,
    )

    # Reconnect small gaps in detected vertical borders.
    vertical_lines = cv2.morphologyEx(
        vertical_lines,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)),
    )

    # Join small gaps in borders without aggressively expanding them.
    horizontal_lines = cv2.morphologyEx(
        horizontal_lines,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)),
    )

    vertical_lines = cv2.morphologyEx(
        vertical_lines,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)),
    )

    return binary, horizontal_lines, vertical_lines


def create_grid_overlay(
    image: np.ndarray,
    horizontal_lines: np.ndarray,
    vertical_lines: np.ndarray,
) -> np.ndarray:
    """Draw detected horizontal and vertical lines over the source image."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Horizontal detections in red.
    overlay[horizontal_lines > 0] = (0, 0, 255)

    # Vertical detections in blue.
    overlay[vertical_lines > 0] = (255, 0, 0)

    # Where both overlap, show the intersection in green.
    intersections = (horizontal_lines > 0) & (vertical_lines > 0)
    overlay[intersections] = (0, 255, 0)

    return cv2.addWeighted(
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
        0.65,
        overlay,
        0.75,
        0,
    )

def calculate_projection_profiles(
    horizontal_lines: np.ndarray,
    vertical_lines: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate pixel-count profiles for horizontal and vertical lines.

    The horizontal profile contains one value per image row.
    The vertical profile contains one value per image column.
    """
    horizontal_profile = np.count_nonzero(horizontal_lines, axis=1)
    vertical_profile = np.count_nonzero(vertical_lines, axis=0)

    return horizontal_profile, vertical_profile


def find_line_positions(
    profile: np.ndarray,
    threshold_ratio: float = 0.35,
    max_gap: int = 8,
) -> list[int]:
    """
    Find line positions by grouping neighbouring high values in a profile.

    Args:
        profile: One-dimensional projection profile.
        threshold_ratio: Fraction of the maximum profile value used as threshold.
        max_gap: Maximum gap between active positions to merge.

    Returns:
        Estimated centre position of each detected line.
    """
    if profile.size == 0 or profile.max() == 0:
        return []

    threshold = profile.max() * threshold_ratio
    active_positions = np.flatnonzero(profile >= threshold)

    if len(active_positions) == 0:
        return []

    # Group nearby active positions.
    groups = []
    current_group = [active_positions[0]]

    for position in active_positions[1:]:
        if position - current_group[-1] <= max_gap + 1:
            current_group.append(position)
        else:
            groups.append(current_group)
            current_group = [position]

    groups.append(current_group)

    # Calculate a weighted centre for each group.
    line_positions = []

    for group in groups:
        weights = profile[group]
        centre = np.average(group, weights=weights)
        line_positions.append(round(centre))

    return line_positions


def draw_line_positions(
    image: np.ndarray,
    horizontal_positions: list[int],
    vertical_positions: list[int],
) -> np.ndarray:
    """Draw estimated line positions over a grayscale image."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape

    for y in horizontal_positions:
        cv2.line(
            overlay,
            (0, y),
            (width - 1, y),
            (0, 0, 255),
            2,
        )

    for x in vertical_positions:
        cv2.line(
            overlay,
            (x, 0),
            (x, height - 1),
            (255, 0, 0),
            2,
        )

    return overlay

def fit_horizontal_lines(
    horizontal_mask: np.ndarray,
    approximate_positions: list[int],
    band: int = 12,
    bin_width: int = 20,
) -> list[tuple[float, float]]:
    """
    Fit a straight line y = mx + b to each detected horizontal border.

    The mask is divided into vertical bins. Within each bin, the
    detected border pixels are averaged to estimate the local y-coordinate.

    Returns:
        A list of (slope, intercept) tuples.
    """
    height, width = horizontal_mask.shape
    fitted_lines = []

    for approximate_y in approximate_positions:
        points = []

        for x_start in range(0, width, bin_width):
            x_end = min(x_start + bin_width, width)

            y_start = max(0, approximate_y - band)
            y_end = min(height, approximate_y + band + 1)

            region = horizontal_mask[y_start:y_end, x_start:x_end]

            # Find the vertical coordinates of detected pixels.
            local_y, local_x = np.nonzero(region)

            if len(local_y) == 0:
                continue

            # Estimate the border's position in this bin.
            estimated_y = y_start + np.mean(local_y)
            estimated_x = x_start + np.mean(local_x)

            points.append((estimated_x, estimated_y))

        if len(points) < 2:
            fitted_lines.append((0.0, float(approximate_y)))
            continue

        points = np.asarray(points)
        x_values = points[:, 0]
        y_values = points[:, 1]

        # Least-squares fit: y = mx + b.
        slope, intercept = np.polyfit(x_values, y_values, 1)

        fitted_lines.append((float(slope), float(intercept)))

    return fitted_lines


def draw_fitted_horizontal_lines(
    image: np.ndarray,
    fitted_lines: list[tuple[float, float]],
    vertical_positions: list[int],
) -> np.ndarray:
    """Draw fitted horizontal lines and detected vertical lines."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape

    for slope, intercept in fitted_lines:
        y_left = round(intercept)
        y_right = round(slope * (width - 1) + intercept)

        cv2.line(
            overlay,
            (0, y_left),
            (width - 1, y_right),
            (0, 0, 255),
            2,
        )

    for x in vertical_positions:
        cv2.line(
            overlay,
            (x, 0),
            (x, height - 1),
            (255, 0, 0),
            2,
        )

    return overlay


def fit_vertical_lines(
    vertical_mask: np.ndarray,
    approximate_positions: list[int],
    band: int = 12,
    bin_height: int = 20,
) -> list[tuple[float, float]]:
    """
    Fit a straight line x = ay + c to each detected vertical border.
    """
    height, width = vertical_mask.shape
    fitted_lines = []

    for approximate_x in approximate_positions:
        points = []

        for y_start in range(0, height, bin_height):
            y_end = min(y_start + bin_height, height)

            x_start = max(0, approximate_x - band)
            x_end = min(width, approximate_x + band + 1)

            region = vertical_mask[y_start:y_end, x_start:x_end]

            local_y, local_x = np.nonzero(region)

            if len(local_x) == 0:
                continue

            estimated_x = x_start + np.mean(local_x)
            estimated_y = y_start + np.mean(local_y)

            points.append((estimated_y, estimated_x))

        if len(points) < 2:
            fitted_lines.append((0.0, float(approximate_x)))
            continue

        points = np.asarray(points)
        y_values = points[:, 0]
        x_values = points[:, 1]

        slope, intercept = np.polyfit(y_values, x_values, 1)

        fitted_lines.append((float(slope), float(intercept)))

    return fitted_lines


def draw_fitted_grid(
    image: np.ndarray,
    horizontal_lines: list[tuple[float, float]],
    vertical_lines: list[tuple[float, float]],
) -> np.ndarray:
    """Draw fitted horizontal and vertical borders over an image."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape

    # Horizontal lines: y = mx + b.
    for slope, intercept in horizontal_lines:
        y_left = round(intercept)
        y_right = round(slope * (width - 1) + intercept)

        cv2.line(
            overlay,
            (0, y_left),
            (width - 1, y_right),
            (0, 0, 255),
            2,
        )

    # Vertical lines: x = ay + c.
    for slope, intercept in vertical_lines:
        x_top = round(intercept)
        x_bottom = round(slope * (height - 1) + intercept)

        cv2.line(
            overlay,
            (x_top, 0),
            (x_bottom, height - 1),
            (255, 0, 0),
            2,
        )

    return overlay


def calculate_intersections(
    horizontal_lines: list[tuple[float, float]],
    vertical_lines: list[tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """
    Calculate intersections between fitted horizontal and vertical lines.

    Horizontal lines: y = mx + b
    Vertical lines:   x = ay + c

    Returns a matrix of (x, y) intersection coordinates.
    """
    intersections = []

    for horizontal_slope, horizontal_intercept in horizontal_lines:
        row = []

        for vertical_slope, vertical_intercept in vertical_lines:
            denominator = 1 - horizontal_slope * vertical_slope

            if abs(denominator) < 1e-10:
                raise ValueError("Lines are parallel or nearly parallel.")

            y = (
                horizontal_slope * vertical_intercept
                + horizontal_intercept
            ) / denominator

            x = vertical_slope * y + vertical_intercept

            row.append((float(x), float(y)))

        intersections.append(row)

    return intersections


def draw_intersections(
    image: np.ndarray,
    intersections: list[list[tuple[float, float]]],
) -> np.ndarray:
    """Draw calculated grid intersections over the source image."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for row in intersections:
        for x, y in row:
            cv2.circle(
                overlay,
                (round(x), round(y)),
                4,
                (0, 255, 0),
                -1,
            )

    return overlay

def calculate_intersections(horizontal_lines, vertical_lines):
    """
    Calculate the intersection of every fitted horizontal and vertical line.

    Each horizontal line is represented by y = mh*x + bh.
    Each vertical line is represented by x = mv*y + bv.

    Returns a 2D list indexed as [row_boundary][column_boundary].
    """
    intersections = []

    for mh, bh in horizontal_lines:
        row_intersections = []

        for mv, bv in vertical_lines:
            denominator = 1 - mh * mv

            y = (mh * bv + bh) / denominator
            x = mv * y + bv

            row_intersections.append((x, y))

        intersections.append(row_intersections)

    return intersections


def extract_cell(image, corners, output_size):
    """
    Perspective-correct a quadrilateral cell and return its image.

    corners must be ordered: top-left, top-right, bottom-right, bottom-left.
    output_size is (width, height).
    """
    source_points = np.array(corners, dtype=np.float32)

    # Move each corner slightly towards the cell centre
    # to exclude the printed grid borders.
    centre = source_points.mean(axis=0)

    inset = 2.5

    vectors = centre - source_points
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)

    source_points += inset * vectors / lengths

    width, height = output_size

    destination_points = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(
        source_points,
        destination_points,
    )

    return cv2.warpPerspective(image, transform, (width, height))