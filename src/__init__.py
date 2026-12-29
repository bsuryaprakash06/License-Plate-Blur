"""License plate detection and privacy redaction utilities using OpenCV."""

from src.plate_blur import (
    annotate_plates,
    apply_gaussian_redaction,
    apply_nms,
    apply_pixelation,
    apply_solid_mask,
    blur_regions,
    detect_plates,
    detect_plates_clahe,
    detect_plates_contour_fallback,
    load_image,
    load_plate_cascade,
    redact_plates,
)

__all__ = [
    "annotate_plates",
    "apply_gaussian_redaction",
    "apply_nms",
    "apply_pixelation",
    "apply_solid_mask",
    "blur_regions",
    "detect_plates",
    "detect_plates_clahe",
    "detect_plates_contour_fallback",
    "load_image",
    "load_plate_cascade",
    "redact_plates",
]
