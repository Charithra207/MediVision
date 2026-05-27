# MediVision - Biomedical Digital Image Processing Dashboard

A Streamlit web dashboard for biomedical Digital Image Processing (DIP), built with Python, OpenCV, NumPy, and SciPy.

---

## Features

### Activity 1 – Image Enhancement & Restoration
Upload a grayscale medical image (X-ray, MRI, CT scan) and apply:

| # | Technique |
|---|-----------|
| 1 | Negative Transformation |
| 2 | Log Transformation (adjustable constant c) |
| 3 | Gamma Correction (adjustable gamma slider) |
| 4 | Contrast Stretching |
| 5 | Mean Filter (kernel size slider) |
| 6 | Median Filter |
| 7 | Gaussian Filter (sigma slider) |
| 8 | Unsharp Mask Sharpening |
| 9 | Salt-and-Pepper Noise Addition + Removal |
| 10 | Motion Blur Simulation + Deblurring via `cv2.filter2D` |
| 11 | Wiener Filter via `scipy.signal.wiener` |

### Activity 2 – Segmentation, Morphology & Color
Upload a grayscale image and a color fundus image and apply:

| # | Technique | Image Type |
|---|-----------|------------|
| 1 | Otsu Global Thresholding | Grayscale |
| 2 | Sobel Edge Detection | Grayscale |
| 3 | K-Means Segmentation (k=3) | Grayscale |
| 4 | Erosion | Grayscale |
| 5 | Dilation | Grayscale |
| 6 | Opening | Grayscale |
| 7 | Closing | Grayscale |
| 8 | RGB to HSV Conversion (all 3 channels) | Color |
| 9 | Color Enhancement (alpha & beta sliders) | Color |
| 10 | Color Smoothing with Gaussian Blur | Color |

---

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run medivision_app.py
```

---

## Tech Stack

- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/)
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [Pillow](https://python-pillow.org/)

---

*For educational and research purposes in medical image analysis.*
