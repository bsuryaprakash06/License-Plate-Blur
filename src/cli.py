"""Command-line runner for license plate detection and privacy redaction."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2

from src.plate_blur import (
    annotate_plates,
    detect_plates,
    detect_plates_clahe,
    detect_plates_contour_fallback,
    load_image,
    redact_plates,
)

METHODS = ("detect", "median", "gaussian", "pixelate", "solid", "all")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the license plate blur CLI."""
    parser = argparse.ArgumentParser(
        description="Detect license plates and apply privacy-preserving redaction."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("car_plate.jpg"),
        help="Path to the input vehicle image (default: car_plate.jpg).",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="all",
        help="Redaction method or 'detect' to draw boxes only (default: all).",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Use CLAHE-enhanced Haar detection with Non-Maximum Suppression.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where output images are written (default: output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run plate detection and redaction from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    image = load_image(args.input, grayscale=False)
    stem = args.input.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    boxes = detect_plates_clahe(image) if args.clahe else detect_plates(image)
    if not boxes:
        boxes = detect_plates_contour_fallback(image)
        print(f"Haar found 0 plates; contour fallback returned {len(boxes)} candidate(s).")
    else:
        print(f"Detected {len(boxes)} plate region(s).")

    selected = METHODS[:-1] if args.method == "all" else (args.method,)
    for method in selected:
        out = annotate_plates(image, boxes) if method == "detect" else redact_plates(image, boxes, method=method)  # type: ignore[arg-type]
        cv2.imwrite(str(args.output_dir / f"{stem}_{method}.png"), out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
