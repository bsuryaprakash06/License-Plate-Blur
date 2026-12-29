# License Plate Detection and Blurring

## Overview
This repository provides an automated computer vision workflow to detect vehicle license plates and apply privacy-preserving blurring using OpenCV and Python. It employs a pre-trained Haar Cascade classifier to locate license plate regions of interest (ROI) within input images. Detected plate regions are subsequently processed using median filtering to obscure identifying numbers and characters while maintaining the integrity of the surrounding image.

## Prerequisites
Ensure Python 3.8 or higher is installed. The required third-party libraries can be installed via `pip`:

- `opencv-python`: Image processing, Haar cascade detection, and filtering functions.
- `numpy`: Numerical array manipulations for image representations.
- `matplotlib`: Visualization and image comparison display.
- `notebook` (or `jupyterlab`): Environment for running Jupyter notebooks.

### Model Weights
The required pre-trained Haar Cascade model (`haarcascade_licence_plate_rus_16stages.xml`) is included directly in the repository root. No additional external weights or asset downloads are necessary.

## How to Run

1. **Clone the repository and enter the directory**:
   ```bash
   git clone https://github.com/<username>/License-Plate-Blur.git
   cd License-Plate-Blur
   ```

2. **(Optional) Set up a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install opencv-python numpy matplotlib notebook
   ```

4. **Launch the notebook**:
   ```bash
   jupyter notebook License-Plate-Detection.ipynb
   ```

5. **Execute the cells**:
   Run the notebook cells sequentially to load `car_plate.jpg`, run detection with `detect_plate()`, and generate the blurred output with `detect_and_blur_plate()`.

To run the pipeline as a standalone Python snippet:
```python
import cv2

# Load image and classifier
img = cv2.imread('car_plate.jpg')
plate_cascade = cv2.CascadeClassifier('haarcascade_licence_plate_rus_16stages.xml')

# Detect plates and apply median blur to the ROI
plate_rects = plate_cascade.detectMultiScale(img)
for (x, y, w, h) in plate_rects:
    roi = img[y:y+h, x:x+w]
    roi = cv2.medianBlur(roi, 35)
    img[y:y+h, x:x+w] = roi

# Save or display output
cv2.imwrite('car_plate_blurred.jpg', img)
```

## Advanced Techniques

In addition to the basic Haar median-blur pipeline above, `src/plate_blur.py` and the updated notebook (`License-Plate-Detection.ipynb`) include:

| Technique | Function | Purpose |
| :--- | :--- | :--- |
| **CLAHE + NMS Detection** | `detect_plates_clahe`, `apply_nms` | Improves contrast prior to Haar detection and merges overlapping boxes |
| **Contour Fallback Detector** | `detect_plates_contour_fallback` | Locates rectangular plate candidates via vertical Sobel edges and morphological closing |
| **Mosaic Pixelation** | `apply_pixelation` | Irreversible block-mosaic redaction resistant to sharpening/deblurring |
| **Gaussian Redaction** | `apply_gaussian_redaction` | Configurable Gaussian blur redaction |
| **Solid Opaque Mask** | `apply_solid_mask` | Complete black-box removal of plate characters |

## Project Structure

```text
License-Plate-Blur/
├── src/
│   ├── __init__.py
│   ├── plate_blur.py                           # Detection, NMS, contour fallback, and redaction helpers
│   └── cli.py                                  # Command-line runner for all redaction modes
├── tests/
│   ├── __init__.py
│   └── test_plate_blur.py                      # Unit tests covering detection, redaction, and CLI
├── License-Plate-Detection.ipynb               # Notebook with basic & advanced techniques + outputs
├── car_plate.jpg                               # Sample vehicle image
├── haarcascade_licence_plate_rus_16stages.xml  # Pre-trained Haar cascade weights
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

## CLI Usage and Testing

Run all detection and redaction modes via the CLI:

```bash
python -m src.cli --input car_plate.jpg --method all --clahe --output-dir output
```

Run a single irreversible mosaic redaction:

```bash
python -m src.cli --input car_plate.jpg --method pixelate --clahe --output-dir output
```

Run the unit test suite:

```bash
python -m pytest -v
```

## Results
The code produces outputs for three distinct visualization stages:
- **Detection**: The classifier detects the license plate and draws a red rectangular bounding box (`(0, 0, 255)`, 2-pixel thickness) around the region.
- **Privacy Blurring**: A median blur filter with a kernel size of 35 (`cv2.medianBlur(roi, 35)`) is applied exclusively to the region of interest, effectively obscuring all text and registration numbers.
- **Comparative Output**: A two-panel Matplotlib plot displays a side-by-side comparison labeled "Before" (original image) and "After" (image with the blurred license plate).

## References
- OpenCV Cascade Classifier Documentation: https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html
- Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. In *Proceedings of the 2001 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*.
- OpenCV Haar Cascades Model Repository: https://github.com/opencv/opencv/tree/master/data/haarcascades

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
