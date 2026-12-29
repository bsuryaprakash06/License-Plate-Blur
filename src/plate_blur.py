"""Core and advanced license plate detection and privacy redaction helpers."""

from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

Box = Tuple[int, int, int, int]
RedactionMethod = Literal["median", "gaussian", "pixelate", "solid"]

DEFAULT_CASCADE = Path(__file__).resolve().parent.parent / "haarcascade_licence_plate_rus_16stages.xml"


def load_image(path: Union[str, Path], grayscale: bool = False) -> np.ndarray:
    """Load an image from disk after validating that the file exists."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(image_path), flag)
    if image is None:
        raise ValueError(f"Failed to decode image file: {image_path}")
    return image


def load_plate_cascade(cascade_path: Optional[Union[str, Path]] = None) -> cv2.CascadeClassifier:
    """Load the Haar cascade classifier for license plates."""
    path = Path(cascade_path) if cascade_path is not None else DEFAULT_CASCADE
    if not path.is_file():
        raise FileNotFoundError(f"Cascade XML not found: {path}")
    classifier = cv2.CascadeClassifier(str(path))
    if classifier.empty():
        raise ValueError(f"Failed to load cascade classifier: {path}")
    return classifier


def apply_nms(boxes: Sequence[Box], iou_threshold: float = 0.35) -> List[Box]:
    """Suppress overlapping bounding boxes using greedy Non-Maximum Suppression."""
    if not boxes:
        return []
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0.0 and 1.0.")

    rects = np.array(boxes, dtype=np.float32)
    x1 = rects[:, 0]
    y1 = rects[:, 1]
    x2 = rects[:, 0] + rects[:, 2]
    y2 = rects[:, 1] + rects[:, 3]
    areas = rects[:, 2] * rects[:, 3]
    order = areas.argsort()[::-1]

    keep: List[Box] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(tuple(int(v) for v in boxes[idx]))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


def detect_plates(
    image: np.ndarray,
    cascade_path: Optional[Union[str, Path]] = None,
    scale_factor: float = 1.1,
    min_neighbors: int = 3,
) -> List[Box]:
    """Detect license plate bounding boxes with the Haar cascade."""
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    cascade = load_plate_cascade(cascade_path)
    rects = cascade.detectMultiScale(image, scaleFactor=scale_factor, minNeighbors=min_neighbors)
    return [tuple(int(v) for v in r) for r in rects]


def detect_plates_clahe(
    image: np.ndarray,
    cascade_path: Optional[Union[str, Path]] = None,
    scale_factor: float = 1.08,
    min_neighbors: int = 3,
    iou_threshold: float = 0.35,
) -> List[Box]:
    """Run CLAHE-enhanced grayscale Haar plate detection followed by NMS."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    cascade = load_plate_cascade(cascade_path)
    rects = cascade.detectMultiScale(enhanced, scaleFactor=scale_factor, minNeighbors=min_neighbors)
    raw = [tuple(int(v) for v in r) for r in rects]
    return apply_nms(raw, iou_threshold=iou_threshold)


def detect_plates_contour_fallback(
    image: np.ndarray,
    min_aspect: float = 2.0,
    max_aspect: float = 6.0,
    min_area: int = 1200,
) -> List[Box]:
    """Heuristic license-plate candidate detector using vertical Sobel edges and morphology."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    grad_x = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3)
    abs_grad = cv2.convertScaleAbs(grad_x)
    _, thresh = cv2.threshold(abs_grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: List[Box] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect = w / float(max(h, 1))
        if area >= min_area and min_aspect <= aspect <= max_aspect:
            candidates.append((int(x), int(y), int(w), int(h)))
    return apply_nms(candidates, iou_threshold=0.35)


def _clamp_box(box: Box, height: int, width: int) -> Tuple[int, int, int, int]:
    x, y, bw, bh = box
    return max(0, x), max(0, y), min(width, x + bw), min(height, y + bh)


def blur_regions(image: np.ndarray, boxes: Sequence[Box], kernel_size: int = 35) -> np.ndarray:
    """Redact bounding boxes using median blur."""
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    out = image.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = _clamp_box(box, h, w)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = cv2.medianBlur(out[y1:y2, x1:x2], k)
    return out


def apply_gaussian_redaction(
    image: np.ndarray,
    boxes: Sequence[Box],
    kernel_size: int = 51,
    sigma: float = 30.0,
) -> np.ndarray:
    """Redact bounding boxes using strong Gaussian blurring."""
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    out = image.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = _clamp_box(box, h, w)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), sigma)
    return out


def apply_pixelation(image: np.ndarray, boxes: Sequence[Box], blocks: int = 8) -> np.ndarray:
    """Redact bounding boxes using irreversible block-mosaic pixelation."""
    if blocks < 1:
        raise ValueError("blocks must be >= 1.")
    out = image.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = _clamp_box(box, h, w)
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
            small_w = max(1, blocks)
            small_h = max(1, int(blocks * (rh / float(max(rw, 1)))))
            temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(temp, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return out


def apply_solid_mask(
    image: np.ndarray,
    boxes: Sequence[Box],
    color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Redact bounding boxes using a solid opaque rectangle."""
    out = image.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = _clamp_box(box, h, w)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness=-1)
    return out


def redact_plates(
    image: np.ndarray,
    boxes: Sequence[Box],
    method: RedactionMethod = "pixelate",
) -> np.ndarray:
    """Apply the chosen privacy redaction method to all detected boxes."""
    if method == "median":
        return blur_regions(image, boxes)
    if method == "gaussian":
        return apply_gaussian_redaction(image, boxes)
    if method == "pixelate":
        return apply_pixelation(image, boxes)
    if method == "solid":
        return apply_solid_mask(image, boxes)
    raise ValueError(f"Unsupported redaction method: {method}")


def annotate_plates(
    image: np.ndarray,
    boxes: Sequence[Box],
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 3,
    label: str = "Plate",
) -> np.ndarray:
    """Draw bounding boxes around detected license plates."""
    out = image.copy()
    for (x, y, bw, bh) in boxes:
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness)
        if label:
            cv2.putText(out, label, (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out
