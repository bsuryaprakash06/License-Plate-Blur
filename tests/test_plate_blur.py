"""Unit tests for license plate detection and privacy redaction."""

from pathlib import Path

import numpy as np
import pytest

from src.cli import main as cli_main
from src.plate_blur import (
    apply_nms,
    detect_plates,
    detect_plates_clahe,
    detect_plates_contour_fallback,
    load_image,
    redact_plates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = REPO_ROOT / "car_plate.jpg"


@pytest.fixture
def sample_img() -> np.ndarray:
    return load_image(SAMPLE_IMAGE, grayscale=False)


def test_load_missing_image_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


def test_detect_plates_and_clahe_nms(sample_img):
    boxes = detect_plates(sample_img)
    clahe_boxes = detect_plates_clahe(sample_img)
    assert len(boxes) >= 1
    assert len(clahe_boxes) >= 1
    assert len(apply_nms([(10, 10, 80, 40), (12, 12, 78, 38)])) == 1


def test_contour_fallback_returns_valid_boxes(sample_img):
    candidates = detect_plates_contour_fallback(sample_img)
    assert isinstance(candidates, list)
    for (x, y, w, h) in candidates:
        assert w > 0 and h > 0 and x >= 0 and y >= 0


@pytest.mark.parametrize("method", ["median", "gaussian", "pixelate", "solid"])
def test_redact_methods_modify_plate_region(sample_img, method):
    box = (40, 40, 120, 50)
    redacted = redact_plates(sample_img, [box], method=method)
    assert redacted.shape == sample_img.shape
    assert not np.array_equal(redacted[40:90, 40:160], sample_img[40:90, 40:160])
    if method == "solid":
        assert int(redacted[40:90, 40:160].sum()) == 0


def test_redact_rejects_invalid_method(sample_img):
    with pytest.raises(ValueError, match="Unsupported"):
        redact_plates(sample_img, [(0, 0, 10, 10)], method="blur")  # type: ignore[arg-type]


def test_cli_generates_all_outputs(tmp_path: Path):
    exit_code = cli_main(["--input", str(SAMPLE_IMAGE), "--method", "all", "--clahe", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    for method in ("detect", "median", "gaussian", "pixelate", "solid"):
        assert (tmp_path / f"car_plate_{method}.png").is_file()
