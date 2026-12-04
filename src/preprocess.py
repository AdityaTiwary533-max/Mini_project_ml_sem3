"""Image loading, GrabCut background removal, and Fashion-MNIST formatting."""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config.settings import FASHION_MNIST_SIZE, IMAGE_SIZE


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image as an RGB uint8 array with friendly error handling."""
    path = Path(image_path)
    if not path.exists():
        raise ValueError(f"Image file not found: {path}")

    try:
        with Image.open(path) as img:
            # Respect phone camera EXIF rotation before converting to RGB
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.array(img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            f"Could not read '{path.name}' as a valid image. Please upload a PNG or JPG photo."
        ) from exc

    if rgb.ndim != 3 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise ValueError("Image is too small or invalid. Please use a clearer photo.")
    return rgb


def resize_image(image_rgb: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Resize RGB image to a fixed (width, height) for consistent processing."""
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)


def _center_crop_mask(height: int, width: int, keep_ratio: float = 0.7) -> np.ndarray:
    """Create a centered rectangular foreground mask as a safe GrabCut fallback."""
    mask = np.zeros((height, width), dtype=np.uint8)
    margin_y = int(height * (1.0 - keep_ratio) / 2.0)
    margin_x = int(width * (1.0 - keep_ratio) / 2.0)
    mask[margin_y : height - margin_y, margin_x : width - margin_x] = 255
    return mask


def remove_background_grabcut(
    image_rgb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Remove background with OpenCV GrabCut; fall back to center crop if mask fails."""
    h, w = image_rgb.shape[:2]
    rect = (
        max(1, int(w * 0.08)),
        max(1, int(h * 0.08)),
        max(4, int(w * 0.84)),
        max(4, int(h * 0.84)),
    )

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)

    method = "grabcut"
    try:
        # GrabCut expects BGR images in OpenCV
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.grabCut(image_bgr, gc_mask, rect, bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        fg_fraction = float(np.mean(fg_mask > 0))

        # Fall back if GrabCut kept almost nothing or almost the whole frame
        if fg_fraction < 0.05 or fg_fraction > 0.95:
            fg_mask = _center_crop_mask(h, w)
            method = "center_crop_fallback"
    except cv2.error:
        fg_mask = _center_crop_mask(h, w)
        method = "center_crop_fallback"

    masked_rgb = cv2.bitwise_and(image_rgb, image_rgb, mask=fg_mask)
    return masked_rgb, fg_mask, method


def to_fashion_mnist_format(
    image_rgb: np.ndarray,
    fg_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert an item photo to 28x28 grayscale (light garment on dark background)."""
    if fg_mask is None:
        _, fg_mask, _ = remove_background_grabcut(image_rgb)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(fg_mask > 0)
    if len(ys) == 0 or len(xs) == 0:
        fg_mask = _center_crop_mask(image_rgb.shape[0], image_rgb.shape[1])
        ys, xs = np.where(fg_mask > 0)

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop_gray = gray[y1:y2, x1:x2].astype(np.float32)
    crop_mask = fg_mask[y1:y2, x1:x2] > 0

    # Invert dark garments so foreground silhouette stands out like Fashion-MNIST
    fg_pixels = crop_gray[crop_mask]
    if fg_pixels.size > 0 and float(fg_pixels.mean()) < 110.0:
        crop_gray = 255.0 - crop_gray

    # Stretch foreground contrast and keep background strictly black (0)
    fg_vals = crop_gray[crop_mask]
    if fg_vals.size > 0:
        lo, hi = float(fg_vals.min()), float(fg_vals.max())
        if hi - lo > 5.0:
            crop_gray = np.clip((crop_gray - lo) / (hi - lo) * 205.0 + 50.0, 0, 255)
        else:
            crop_gray = np.full_like(crop_gray, 180.0)
    crop_gray[~crop_mask] = 0.0

    # Fit inside 24x24 preserving aspect ratio, then center on a 28x28 dark canvas
    ch, cw = crop_gray.shape
    scale = 24.0 / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop_gray.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros(FASHION_MNIST_SIZE, dtype=np.uint8)
    top = (FASHION_MNIST_SIZE[0] - new_h) // 2
    left = (FASHION_MNIST_SIZE[1] - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def preprocess_image(image_path: str | Path) -> dict:
    """Run full preprocessing pipeline on a garment photo."""
    raw_rgb = load_image(image_path)
    resized_rgb = resize_image(raw_rgb, IMAGE_SIZE)
    masked_rgb, fg_mask, method = remove_background_grabcut(resized_rgb)
    fmnist_img = to_fashion_mnist_format(resized_rgb, fg_mask)
    return {
        "rgb": resized_rgb,
        "masked_rgb": masked_rgb,
        "mask": fg_mask,
        "method": method,
        "fashion_mnist_28x28": fmnist_img,
    }
