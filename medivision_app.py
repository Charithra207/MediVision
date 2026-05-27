# -*- coding: utf-8 -*-
"""
MediVision - Biomedical Digital Image Processing Dashboard
Built with Streamlit, OpenCV, NumPy, SciPy
"""

import streamlit as st
import cv2
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter
from PIL import Image

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediVision - Biomedical Image Processing",
    page_icon="hospital",
    layout="wide",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a6fa8;
        text-align: center;
        padding-bottom: 0.3rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .context-box {
        background-color: #e8f4fd;
        border-left: 4px solid #1a6fa8;
        padding: 0.6rem 1rem;
        border-radius: 4px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        color: #1a3a5c;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">MediVision</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Biomedical Digital Image Processing Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ─── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.image(
    "https://img.icons8.com/color/96/hospital.png", width=80
)
st.sidebar.title("MediVision")
st.sidebar.markdown("**Biomedical DIP Tool**")
st.sidebar.markdown("---")
activity = st.sidebar.radio(
    "Select Activity",
    [
        "Activity 1: Enhancement & Restoration",
        "Activity 2: Segmentation, Morphology & Color",
    ],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Supported formats:** PNG, JPG, BMP, TIFF")
st.sidebar.markdown("*For research & educational use*")


# ─── Helpers ────────────────────────────────────────────────────────────────
def normalize_u8(img: np.ndarray) -> np.ndarray:
    """Normalize any float/int array to uint8 [0, 255]."""
    out = cv2.normalize(img.astype(np.float64), None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def side_by_side(left, right, left_label="Original", right_label="Processed"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{left_label}**")
        st.image(left, use_container_width=True, clamp=True)
    with c2:
        st.markdown(f"**{right_label}**")
        st.image(right, use_container_width=True, clamp=True)


def medical_note(text: str):
    st.markdown(
        f'<div class="context-box"><b>Medical Context:</b> {text}</div>',
        unsafe_allow_html=True,
    )


def load_gray(uploaded) -> np.ndarray:
    data = np.frombuffer(uploaded.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img


def load_color(uploaded) -> np.ndarray:
    """Returns RGB uint8 array."""
    data = np.frombuffer(uploaded.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ════════════════════════════════════════════════════════════════════════════
#  ACTIVITY 1 – Image Enhancement & Restoration
# ════════════════════════════════════════════════════════════════════════════
if activity == "Activity 1: Enhancement & Restoration":
    st.header("Activity 1 – Image Enhancement & Restoration")
    st.markdown(
        "Upload a **grayscale** medical image (X-ray, MRI, CT scan) and choose a technique below."
    )

    uploaded = st.file_uploader(
        "Upload Grayscale Medical Image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="act1",
    )

    if uploaded:
        img = load_gray(uploaded)
        if img is None:
            st.error("Could not decode image. Please upload a valid file.")
            st.stop()

        st.success("Image loaded successfully.")
        st.markdown("**Original Image**")
        st.image(img, use_container_width=False, width=400, clamp=True)
        st.markdown("---")

        technique = st.selectbox(
            "Select Technique",
            [
                "1. Negative Transformation",
                "2. Log Transformation",
                "3. Gamma Correction",
                "4. Contrast Stretching",
                "5. Mean Filter",
                "6. Median Filter",
                "7. Gaussian Filter",
                "8. Unsharp Mask Sharpening",
                "9. Salt-and-Pepper Noise + Removal",
                "10. Motion Blur + Deblurring",
                "11. Wiener Filter",
            ],
        )

        # ── 1. Negative ──────────────────────────────────────────────────────
        if technique == "1. Negative Transformation":
            st.subheader("1. Negative Transformation")
            medical_note(
                "Inverts pixel intensities. Useful for enhancing subtle details in "
                "dark regions of mammograms and chest X-rays."
            )
            result = 255 - img
            side_by_side(img, result, "Original X-ray / MRI", "Negative (Inverted)")

        # ── 2. Log ───────────────────────────────────────────────────────────
        elif technique == "2. Log Transformation":
            st.subheader("2. Log Transformation")
            medical_note(
                "Expands dark pixel values and compresses bright ones. Enhances "
                "low-intensity structures in CT and MRI scans."
            )
            c = st.slider("Constant c", 1, 100, 40)
            log_img = c * np.log1p(img.astype(np.float32))
            result = normalize_u8(log_img)
            side_by_side(img, result, "Original", f"Log Transform  (c={c})")

        # ── 3. Gamma ─────────────────────────────────────────────────────────
        elif technique == "3. Gamma Correction":
            st.subheader("3. Gamma Correction")
            medical_note(
                "Non-linear brightness adjustment. Gamma < 1 brightens underexposed "
                "X-rays; gamma > 1 darkens overexposed regions."
            )
            gamma = st.slider("Gamma", 0.1, 3.0, 1.0, 0.05)
            result = np.power(img / 255.0, gamma) * 255.0
            result = result.astype(np.uint8)
            side_by_side(img, result, "Original", f"Gamma Corrected  (gamma={gamma})")

        # ── 4. Contrast Stretching ───────────────────────────────────────────
        elif technique == "4. Contrast Stretching":
            st.subheader("4. Contrast Stretching")
            medical_note(
                "Expands the dynamic range of pixel intensities, improving visibility "
                "of anatomical structures in low-contrast images."
            )
            p_low = st.slider("Low percentile", 0, 10, 2)
            p_high = st.slider("High percentile", 90, 100, 98)
            p2, p98 = np.percentile(img, (p_low, p_high))
            denom = float(p98 - p2) if p98 != p2 else 1.0
            result = np.clip((img.astype(np.float32) - p2) * 255.0 / denom, 0, 255).astype(np.uint8)
            side_by_side(img, result, "Original", "Contrast Stretched")

        # ── 5. Mean Filter ───────────────────────────────────────────────────
        elif technique == "5. Mean Filter":
            st.subheader("5. Mean Filter")
            medical_note(
                "Averages pixel values in a local neighborhood to reduce random noise. "
                "Useful for cleaning noisy ultrasound or low-dose CT images."
            )
            k = st.slider("Kernel size", 3, 21, 5, 2)
            result = cv2.blur(img, (k, k))
            side_by_side(img, result, "Original", f"Mean Filtered  ({k}x{k})")

        # ── 6. Median Filter ─────────────────────────────────────────────────
        elif technique == "6. Median Filter":
            st.subheader("6. Median Filter")
            medical_note(
                "Replaces each pixel with the median of its neighborhood. Excellent "
                "for removing salt-and-pepper noise while preserving edges in MRI."
            )
            k = st.slider("Kernel size", 3, 21, 5, 2)
            result = cv2.medianBlur(img, k)
            side_by_side(img, result, "Original", f"Median Filtered  ({k}x{k})")

        # ── 7. Gaussian Filter ───────────────────────────────────────────────
        elif technique == "7. Gaussian Filter":
            st.subheader("7. Gaussian Filter")
            medical_note(
                "Smooths images by applying a Gaussian kernel, reducing high-frequency "
                "noise. Used in preprocessing before segmentation or edge detection."
            )
            sigma = st.slider("Sigma", 0.5, 5.0, 1.5, 0.25)
            result = gaussian_filter(img.astype(np.float32), sigma=sigma)
            result = normalize_u8(result)
            side_by_side(img, result, "Original", f"Gaussian Smoothed  (sigma={sigma})")

        # ── 8. Unsharp Mask ──────────────────────────────────────────────────
        elif technique == "8. Unsharp Mask Sharpening":
            st.subheader("8. Unsharp Mask Sharpening")
            medical_note(
                "Enhances edges and fine details by subtracting a blurred version. "
                "Improves visualization of tissue boundaries and small structures."
            )
            amount = st.slider("Sharpening amount", 0.5, 3.0, 1.5, 0.1)
            blur_sigma = st.slider("Blur sigma", 1, 7, 3, 1)
            blurred = cv2.GaussianBlur(img, (0, 0), blur_sigma)
            result = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
            side_by_side(img, result, "Original", f"Sharpened  (amount={amount})")

        # ── 9. Salt-and-Pepper ───────────────────────────────────────────────
        elif technique == "9. Salt-and-Pepper Noise + Removal":
            st.subheader("9. Salt-and-Pepper Noise Addition & Removal")
            medical_note(
                "Simulates impulse noise common in image transmission. Demonstrates "
                "the effectiveness of median filtering in medical image restoration."
            )
            prob = st.slider("Noise probability", 0.01, 0.15, 0.05, 0.01)
            rng = np.random.default_rng(42)
            noisy = img.copy()
            mask = rng.random(img.shape)
            noisy[mask < prob / 2] = 255          # salt
            noisy[(mask >= prob / 2) & (mask < prob)] = 0  # pepper
            denoised = cv2.medianBlur(noisy, 5)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Original**")
                st.image(img, use_container_width=True, clamp=True)
            with c2:
                st.markdown(f"**Noisy  (p={prob})**")
                st.image(noisy, use_container_width=True, clamp=True)
            with c3:
                st.markdown("**Denoised (Median Filter)**")
                st.image(denoised, use_container_width=True, clamp=True)

        # ── 10. Motion Blur ──────────────────────────────────────────────────
        elif technique == "10. Motion Blur + Deblurring":
            st.subheader("10. Motion Blur Simulation & Deblurring")
            medical_note(
                "Simulates motion artifacts from patient movement during imaging. "
                "Demonstrates restoration via inverse filtering with cv2.filter2D."
            )
            blur_len = st.slider("Motion blur length (px)", 5, 31, 15, 2)

            # Build horizontal motion blur kernel
            k_blur = np.zeros((blur_len, blur_len), dtype=np.float32)
            k_blur[blur_len // 2, :] = 1.0 / blur_len

            blurred = cv2.filter2D(img, -1, k_blur)

            # Approximate inverse (sharpening) kernel
            k_sharp = np.zeros_like(k_blur)
            k_sharp[blur_len // 2, blur_len // 2] = 2.0
            k_sharp -= k_blur
            deblurred = cv2.filter2D(blurred, -1, k_sharp)
            deblurred = np.clip(deblurred, 0, 255).astype(np.uint8)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Original**")
                st.image(img, use_container_width=True, clamp=True)
            with c2:
                st.markdown("**Motion Blurred**")
                st.image(blurred, use_container_width=True, clamp=True)
            with c3:
                st.markdown("**Deblurred**")
                st.image(deblurred, use_container_width=True, clamp=True)

        # ── 11. Wiener Filter ────────────────────────────────────────────────
        elif technique == "11. Wiener Filter":
            st.subheader("11. Wiener Filter Restoration")
            medical_note(
                "Optimal linear filter that minimises mean-square error between "
                "estimated and true signal. Used for denoising MRI, CT, and ultrasound."
            )
            win = st.slider("Filter window size", 3, 15, 5, 2)
            noise_var = st.slider("Noise variance estimate", 10, 2000, 200, 10)
            filtered = signal.wiener(img.astype(np.float64), mysize=win, noise=noise_var)
            result = normalize_u8(filtered)
            side_by_side(img, result, "Original", f"Wiener Filtered  (win={win}, noise={noise_var})")


# ════════════════════════════════════════════════════════════════════════════
#  ACTIVITY 2 – Segmentation, Morphology & Color
# ════════════════════════════════════════════════════════════════════════════
elif activity == "Activity 2: Segmentation, Morphology & Color":
    st.header("Activity 2 – Segmentation, Morphology & Color Processing")
    st.markdown(
        "Upload a **grayscale** image for segmentation/morphology and a **color** "
        "fundus image for color-space processing."
    )

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        gray_file = st.file_uploader(
            "Grayscale Medical Image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="act2_gray",
        )
    with col_up2:
        color_file = st.file_uploader(
            "Color Fundus / Medical Image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="act2_color",
        )

    st.markdown("---")

    # ── Grayscale section ────────────────────────────────────────────────────
    if gray_file:
        gray = load_gray(gray_file)
        if gray is None:
            st.error("Could not decode grayscale image.")
        else:
            st.success("Grayscale image loaded.")
            st.markdown("**Uploaded Grayscale Image**")
            st.image(gray, width=350, clamp=True)
            st.markdown("---")

            gray_tech = st.selectbox(
                "Select Grayscale Technique",
                [
                    "1. Otsu Global Thresholding",
                    "2. Sobel Edge Detection",
                    "3. K-Means Segmentation (k=3)",
                    "4. Erosion",
                    "5. Dilation",
                    "6. Opening",
                    "7. Closing",
                ],
            )

            # ── 1. Otsu ──────────────────────────────────────────────────────
            if gray_tech == "1. Otsu Global Thresholding":
                st.subheader("1. Otsu Global Thresholding")
                medical_note(
                    "Automatically finds the optimal threshold to separate foreground "
                    "(tissue/lesions) from background. Widely used in tumor detection "
                    "and organ segmentation."
                )
                thresh_val, result = cv2.threshold(
                    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                st.markdown(f"*Computed Otsu threshold: **{thresh_val:.1f}***")
                side_by_side(gray, result, "Original Grayscale", "Otsu Binary Mask")

            # ── 2. Sobel ─────────────────────────────────────────────────────
            elif gray_tech == "2. Sobel Edge Detection":
                st.subheader("2. Sobel Edge Detection")
                medical_note(
                    "Detects intensity gradients to highlight organ boundaries, "
                    "tumour margins, and tissue interfaces in medical images."
                )
                sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                magnitude = np.sqrt(sx ** 2 + sy ** 2)
                result = normalize_u8(magnitude)
                side_by_side(gray, result, "Original", "Sobel Edge Map")

            # ── 3. K-Means ───────────────────────────────────────────────────
            elif gray_tech == "3. K-Means Segmentation (k=3)":
                st.subheader("3. K-Means Segmentation  (k=3)")
                medical_note(
                    "Clusters pixels into 3 intensity groups (e.g. background, soft "
                    "tissue, bone). Used in MRI brain segmentation and CT organ "
                    "classification."
                )
                pixels = gray.reshape((-1, 1)).astype(np.float32)
                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    100,
                    0.2,
                )
                _, labels, centers = cv2.kmeans(
                    pixels, 3, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
                )
                centers = np.uint8(centers)
                result = centers[labels.flatten()].reshape(gray.shape)
                side_by_side(gray, result, "Original", "K-Means Segmented (k=3)")

            # ── 4-7. Morphological ops ───────────────────────────────────────
            elif gray_tech in ["4. Erosion", "5. Dilation", "6. Opening", "7. Closing"]:
                op_name = gray_tech.split(". ", 1)[1]
                st.subheader(f"{gray_tech}")
                notes = {
                    "Erosion": (
                        "Shrinks bright regions and removes small noise blobs. "
                        "Used to separate touching structures and eliminate artefacts."
                    ),
                    "Dilation": (
                        "Expands bright regions and fills small holes. "
                        "Used to connect broken structures and enhance features."
                    ),
                    "Opening": (
                        "Erosion then dilation. Removes small bright objects while "
                        "preserving larger shapes. Effective for noise removal."
                    ),
                    "Closing": (
                        "Dilation then erosion. Fills small dark holes and gaps. "
                        "Used to connect nearby structures in segmentation masks."
                    ),
                }
                medical_note(notes[op_name])

                k_size = st.slider("Structuring element size", 3, 21, 5, 2)
                se = np.ones((k_size, k_size), np.uint8)

                # Binarise first for clean morphological results
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                morph_map = {
                    "Erosion": lambda b, s: cv2.erode(b, s, iterations=1),
                    "Dilation": lambda b, s: cv2.dilate(b, s, iterations=1),
                    "Opening": lambda b, s: cv2.morphologyEx(b, cv2.MORPH_OPEN, s),
                    "Closing": lambda b, s: cv2.morphologyEx(b, cv2.MORPH_CLOSE, s),
                }
                result = morph_map[op_name](binary, se)
                side_by_side(
                    binary,
                    result,
                    "Otsu Binary (input)",
                    f"{op_name}  (SE={k_size}x{k_size})",
                )

    st.markdown("---")

    # ── Color section ────────────────────────────────────────────────────────
    if color_file:
        color_rgb = load_color(color_file)
        if color_rgb is None:
            st.error("Could not decode color image.")
        else:
            st.success("Color image loaded.")
            st.markdown("**Uploaded Color Image**")
            st.image(color_rgb, width=350, clamp=True)
            st.markdown("---")

            color_tech = st.selectbox(
                "Select Color Technique",
                [
                    "8. RGB to HSV Conversion",
                    "9. Color Enhancement",
                    "10. Color Smoothing",
                ],
            )

            # ── 8. RGB -> HSV ─────────────────────────────────────────────────
            if color_tech == "8. RGB to HSV Conversion":
                st.subheader("8. RGB to HSV Conversion")
                medical_note(
                    "HSV separates colour (Hue), saturation, and brightness. "
                    "Used in retinal fundus analysis to detect blood vessels, "
                    "haemorrhages, and exudates independently of illumination."
                )
                hsv = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2HSV)
                h, s, v = cv2.split(hsv)

                st.markdown("**Original RGB**")
                st.image(color_rgb, width=350, clamp=True)
                st.markdown("**HSV Channels**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("*Hue  (colour type)*")
                    st.image(h, use_container_width=True, clamp=True)
                with c2:
                    st.markdown("*Saturation  (colour purity)*")
                    st.image(s, use_container_width=True, clamp=True)
                with c3:
                    st.markdown("*Value  (brightness)*")
                    st.image(v, use_container_width=True, clamp=True)

            # ── 9. Color Enhancement ──────────────────────────────────────────
            elif color_tech == "9. Color Enhancement":
                st.subheader("9. Color Enhancement")
                medical_note(
                    "Adjusts contrast (alpha) and brightness (beta) of colour images. "
                    "Improves visibility of vascular structures in fundus images and "
                    "tissue details in histopathology slides."
                )
                alpha = st.slider("Contrast (alpha)", 0.5, 3.0, 1.2, 0.05)
                beta = st.slider("Brightness (beta)", -100, 100, 10, 5)
                result = cv2.convertScaleAbs(color_rgb, alpha=alpha, beta=beta)
                side_by_side(
                    color_rgb,
                    result,
                    "Original Color",
                    f"Enhanced  (alpha={alpha}, beta={beta})",
                )

            # ── 10. Color Smoothing ───────────────────────────────────────────
            elif color_tech == "10. Color Smoothing":
                st.subheader("10. Color Smoothing (Gaussian Blur)")
                medical_note(
                    "Reduces noise in colour medical images while preserving colour "
                    "information. Used in preprocessing fundus and dermoscopy images "
                    "before vessel or lesion segmentation."
                )
                k_size = st.slider("Kernel size (odd)", 3, 25, 9, 2)
                sigma = st.slider("Sigma", 0.5, 5.0, 1.5, 0.25)
                result = cv2.GaussianBlur(color_rgb, (k_size, k_size), sigma)
                side_by_side(
                    color_rgb,
                    result,
                    "Original Color",
                    f"Smoothed  (k={k_size}, sigma={sigma})",
                )

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>MediVision | Biomedical Digital Image Processing | "
    "OpenCV · NumPy · SciPy · Streamlit | For educational & research use only</small></center>",
    unsafe_allow_html=True,
)
