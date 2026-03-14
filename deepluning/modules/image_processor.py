"""OpenCV-based image preprocessing for OCR and chart extraction."""

import cv2
import numpy as np
from pathlib import Path
from typing import Any

from .utils import setup_logging

logger = setup_logging()


def _dynamic_bottom_ratio(h: int, w: int) -> float:
    """ROI bottom ratio 15~35% based on aspect ratio."""
    aspect = w / max(h, 1)
    return 0.15 + 0.2 * (1 - min(aspect, 2) / 2)


def extract_time_axis_roi(
    image: np.ndarray,
    bottom_ratio: float | None = None,
) -> np.ndarray:
    """Crop bottom portion for time axis. If bottom_ratio None, use dynamic 15~35%."""
    h, w = image.shape[:2]
    if bottom_ratio is None:
        bottom_ratio = _dynamic_bottom_ratio(h, w)
    bottom_ratio = max(0.15, min(0.35, bottom_ratio))
    y_start = int(h * (1 - bottom_ratio))
    return image[y_start:h, 0:w]


def extract_full_chart(image: np.ndarray) -> np.ndarray:
    """Extract full chart region (candles + volume + bottom text)."""
    return image.copy()


def preprocess_for_ocr(
    image_path: str,
    bottom_ratio: float | None = None,
    use_contrast: bool = True,
    use_blur: bool = True,
    save_chart_crops: bool = False,
    output_dir: Path | str | None = None,
) -> np.ndarray:
    """
    Full preprocessing: grayscale, contrast enhance, optional blur,
    adaptive threshold, ROI crop (15~35%), denoise.
    """
    path = Path(image_path)
    if not path.exists():
        logger.error("Image not found: %s", image_path)
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    h, w = img.shape[:2]
    if bottom_ratio is None:
        bottom_ratio = _dynamic_bottom_ratio(h, w)
    bottom_ratio = max(0.15, min(0.35, bottom_ratio))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if use_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    if use_blur:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    roi = extract_time_axis_roi(thresh, bottom_ratio)
    denoised = cv2.fastNlMeansDenoising(roi, None, h=10, templateWindowSize=7, searchWindowSize=21)

    if save_chart_crops and output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        full = extract_full_chart(gray)
        full_path = out / f"{path.stem}_chart.png"
        cv2.imwrite(str(full_path), full)
        roi_path = out / f"{path.stem}_roi.png"
        cv2.imwrite(str(roi_path), denoised)

    return denoised
