import cv2
import numpy as np

def create_contact_sheet(
    image_paths: list,
    output_path: str,
    columns: int = 2,
) -> None:
    """Combine extracted row images into a numbered contact sheet."""

    thumbnails = []

    for path in image_paths:
        image = cv2.imread(str(path))

        if image is None:
            continue

        new_width = 500
        new_height = 100

        image = cv2.resize(
            image,
            (new_width, new_height),
        )

        thumbnails.append(image)

    if not thumbnails:
        return

    rows = []

    for i in range(0, len(thumbnails), columns):
        group = thumbnails[i:i + columns]

        while len(group) < columns:
            group.append(
                np.zeros_like(thumbnails[0])
            )

        rows.append(np.hstack(group))

    contact_sheet = np.vstack(rows)

    cv2.imwrite(str(output_path), contact_sheet)