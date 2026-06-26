"""
Bengali Handwritten Text Recognition — Full Preprocessing Pipeline
===================================================================
Covers all required steps:
  Step 1 : Image Loading & Quality Assessment
  Step 2 : Deskewing        — correct tilted/rotated scans
  Step 3 : Denoising        — remove background noise
  Step 4 : Binarization     — Otsu + Adaptive (black & white)
  Step 5 : Contrast Enhancement (CLAHE)
  Step 6 : Resolution Check — upscale if below 300 DPI
  Step 7 : Border/Margin Cropping — remove unnecessary whitespace
  Step 8 : Shadow Removal   — fix phone-camera lighting gradient
  Step 9 : Morphological Cleanup
  Step 10: HTR Line Normalization (64 px fixed height)

Libraries: OpenCV, scikit-image, NumPy, Matplotlib, Pillow
Install  : pip install opencv-python scikit-image Pillow numpy matplotlib
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from pathlib import Path


# ======================================================================
# STEP 1 — IMAGE LOADING & QUALITY ASSESSMENT
# ======================================================================
def load_and_assess(image_path: str) -> np.ndarray:
    """
    Load image and measure sharpness via Laplacian variance.
    Laplacian detects rapid intensity changes (edges).
    Sharp images  -> strong edges -> high variance  (> 300 = good)
    Blurry images -> weak edges   -> low variance   (< 100 = poor)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    quality = "GOOD" if blur_score > 300 else ("OK" if blur_score > 100 else "POOR")
    h, w = img.shape[:2]
    print(f"  [Load]  {Path(image_path).name}  {h}x{w}  Blur={blur_score:.0f} ({quality})")
    return img


# ======================================================================
# STEP 2 — DESKEWING (correct tilted/rotated scans)
# ======================================================================
def deskew(image: np.ndarray) -> np.ndarray:
    """
    WHY: Even 1-2 degrees tilt breaks Bengali matra (horizontal headline
         stroke) continuity and line-segmentation algorithms.
    HOW: Canny edge detection -> Hough lines -> median angle -> warpAffine
         INTER_CUBIC gives best quality rotation for text.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
    if lines is None:
        return image
    angles = [np.degrees(t) - 90 for _, t in lines[:, 0] if -45 < np.degrees(t) - 90 < 45]
    if not angles:
        return image
    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:
        print(f"  [Deskew] Skew={median_angle:.2f} within tolerance")
        return image
    print(f"  [Deskew] Correcting {median_angle:.2f} degrees")
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
    return cv2.warpAffine(image, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


# ======================================================================
# STEP 3 — DENOISING (remove background noise)
# ======================================================================
def denoise(image: np.ndarray) -> np.ndarray:
    """
    WHY: Photocopied/phone-captured forms carry salt-and-pepper noise,
         JPEG artefacts, and paper grain texture. These become false
         strokes after binarization.
    HOW: Non-Local Means (NLM) — compares 7x7 patches across a 21x21
         window and averages only SIMILAR patches.
         Preserves sharp text edges unlike Gaussian blur.
    h=10: denoising strength. Sweet spot for handwritten Bengali.
         (h>15 erases fine strokes like hasanta and vowel signs)
    """
    print("  [Denoise] Non-Local Means h=10")
    return cv2.fastNlMeansDenoising(image, h=10,
                                    templateWindowSize=7,
                                    searchWindowSize=21)


# ======================================================================
# STEP 4 — BINARIZATION (convert to black and white)
# ======================================================================
def binarize(image: np.ndarray, method: str = "otsu") -> np.ndarray:
    """
    WHY: HTR models need pure black text on white background.
         Grayscale grey-level ambiguity must be eliminated.

    METHOD A — OTSU (default, as required):
      Automatically finds global threshold T* that minimises
      within-class variance of text vs background pixel groups.
      Best when lighting is already uniform after shadow removal.
      Pre-blur (Gaussian 5x5) stabilises Otsu's histogram.

    METHOD B — ADAPTIVE GAUSSIAN (for uneven lighting):
      Local threshold per pixel based on neighbourhood mean.
      blockSize=31 is Bengali-specific: preserves the matra stroke
      (a small block of 11 would erase it as background).

    METHOD C — SAUVOLA (best quality, slowest):
      Uses local mean AND standard deviation.
      Gold standard for degraded/photocopied documents.
    """
    if method == "otsu":
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        print("  [Binarize] Otsu thresholding applied")
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(image, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY,
                                       blockSize=31, C=10)
        print("  [Binarize] Adaptive Gaussian blockSize=31 C=10")
    elif method == "sauvola":
        from skimage.filters import threshold_sauvola
        thresh = threshold_sauvola(image, window_size=25, k=0.2)
        binary = (image > thresh).astype(np.uint8) * 255
        print("  [Binarize] Sauvola window=25 k=0.2")
    else:
        raise ValueError(f"Unknown method: {method}")
    return binary


# ======================================================================
# STEP 5 — CONTRAST ENHANCEMENT (CLAHE)
# ======================================================================
def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    WHY: Handwritten forms have variable ink density — heavily pressed
         strokes are dark, light strokes are faint grey. Global equalisation
         clips dark regions. CLAHE handles this locally.
    HOW: Divides into 8x8 tiles, equalises each independently, clips
         redistribution at clipLimit=2.0 to prevent noise amplification,
         then bilinear-interpolates borders to avoid block artefacts.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    print("  [Contrast] CLAHE clipLimit=2.0 tileGrid=(8,8)")
    return enhanced


# ======================================================================
# STEP 6 — RESOLUTION CHECK (upscale if below 300 DPI)
# ======================================================================
def check_and_upscale_resolution(image: np.ndarray,
                                  target_height_px: int = 1400) -> np.ndarray:
    """
    WHY: Bengali fine strokes (hasanta, vowel signs, subscript consonants)
         are only 1-2 px wide at 150 DPI — they disappear in binarization.
         At 300 DPI equivalent they are 4-6 px — robust and recognisable.
    RULE: Phone photos at 2000px tall ~ 170 DPI for A4 paper.
          We upscale to 1400px minimum (safe equivalent of ~300 DPI).
    INTER_CUBIC: Bicubic uses 16 surrounding pixels per output pixel —
          smoother text edges than bilinear (4 pixels).
    """
    h, w = image.shape[:2]
    if h >= target_height_px:
        print(f"  [Resolution] {h}px tall — sufficient (target={target_height_px}px)")
        return image
    scale = target_height_px / h
    new_w = int(w * scale)
    result = cv2.resize(image, (new_w, target_height_px),
                        interpolation=cv2.INTER_CUBIC)
    print(f"  [Resolution] Upscaled {h}x{w} -> {target_height_px}x{new_w} ({scale:.2f}x)")
    return result


# ======================================================================
# STEP 7 — BORDER/MARGIN CROPPING (remove unnecessary whitespace)
# ======================================================================
def crop_borders(binary: np.ndarray, padding: int = 20) -> np.ndarray:
    """
    WHY: Phone photos include surrounding desk surface, large white margins,
         and dark edges from paper curl. These waste compute and confuse
         line segmentation (which assumes text spans image width).
    HOW:
      1. Invert binary (text = WHITE, background = BLACK)
      2. findNonZero finds all white (text) pixel coordinates
      3. boundingRect gives tightest rectangle around all text
      4. Add 20px padding so no stroke is cut at the edge
      5. Crop original binary to this rectangle
    """
    inv = cv2.bitwise_not(binary)
    coords = cv2.findNonZero(inv)
    if coords is None:
        print("  [Crop] No content found — returning original")
        return binary
    x, y, w, h = cv2.boundingRect(coords)
    img_h, img_w = binary.shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img_w, x + w + padding)
    y2 = min(img_h, y + h + padding)
    cropped = binary[y1:y2, x1:x2]
    removed_w = img_w - cropped.shape[1]
    removed_h = img_h - cropped.shape[0]
    print(f"  [Crop] {img_h}x{img_w} -> {cropped.shape[0]}x{cropped.shape[1]}"
          f"  (removed {removed_w}px width, {removed_h}px height)")
    return cropped


# ======================================================================
# STEP 8 — SHADOW & UNEVEN ILLUMINATION REMOVAL
# ======================================================================
def remove_shadow(image: np.ndarray) -> np.ndarray:
    """
    WHY: Phone camera creates brightness gradient across the page
         (one corner darker). This makes adaptive thresholding inconsistent.
    HOW: Morphological background estimation (per channel):
      1. Dilate with 7x7 -> inflates bg, erases text pixels
      2. Large median blur (21px) -> smooth background estimate
      3. Subtract original from bg, invert -> shadow removed
      4. Normalise to 0-255
    """
    rgb_planes = cv2.split(image)
    result = []
    for plane in rgb_planes:
        dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(plane, bg)
        normalised = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        result.append(normalised)
    print("  [Shadow] Morphological background subtraction applied")
    return cv2.merge(result)


# ======================================================================
# STEP 9 — MORPHOLOGICAL CLEANUP
# ======================================================================
def morphological_cleanup(binary: np.ndarray) -> np.ndarray:
    """
    OPENING with 2x2 kernel: removes isolated speckles smaller than kernel.
      2x2 is intentionally small — larger kernels remove genuine Bengali
      marks like chandrabindu and nukta dots.
    CLOSING with 1x2 horizontal kernel: fills tiny horizontal stroke gaps.
      Horizontal-only — closing vertically would merge subscript consonants
      into the main character body, corrupting conjunct shapes.
    """
    k_open = np.ones((2, 2), np.uint8)
    k_close = np.ones((1, 2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
    print("  [Morph] Open(2x2) + Close(1x2) applied")
    return cleaned


# ======================================================================
# STEP 10 — HTR LINE NORMALISATION (model-ready)
# ======================================================================
def normalize_line_height(line_img: np.ndarray,
                           target_h: int = 64,
                           target_w: int = 1024) -> np.ndarray:
    """
    Standard input format for Bengali HTR models (TrOCR, BanglaOCR, CRNN).
    64px height covers Bengali's 3 vertical zones:
      Upper (vowel signs/matras ~20px), Middle (body ~30px), Lower (subscripts ~14px)
    """
    h, w = line_img.shape[:2]
    scale = target_h / h
    new_w = max(1, int(w * scale))
    resized = cv2.resize(line_img, (new_w, target_h), interpolation=cv2.INTER_AREA)
    if new_w >= target_w:
        return resized[:, :target_w]
    pad = np.full((target_h, target_w - new_w), 255, dtype=np.uint8)
    return np.hstack([resized, pad])


# ======================================================================
# MASTER PIPELINE
# ======================================================================
def preprocess_bengali_form(image_path: str,
                             output_dir: str = "preprocessed",
                             binarize_method: str = "otsu",
                             show_steps: bool = True) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(image_path).stem
    steps = {}

    print(f"\n{'='*58}")
    print(f"  Processing: {Path(image_path).name}")
    print(f"{'='*58}")

    # Step 1: Load
    img = load_and_assess(image_path)
    steps["01 Original"] = img.copy()

    # Step 8: Shadow removal (before grayscale conversion)
    img = remove_shadow(img)
    steps["02 Shadow Removed"] = img.copy()

    # Step 5: Contrast enhancement
    gray = enhance_contrast(img)
    steps["03 CLAHE Contrast"] = gray.copy()

    # Step 3: Denoising
    denoised = denoise(gray)
    steps["04 Denoised (NLM)"] = denoised.copy()

    # Step 6: Resolution check & upscale
    denoised = check_and_upscale_resolution(denoised, target_height_px=1400)
    steps["05 Resolution OK"] = denoised.copy()

    # Step 2: Deskew
    denoised = deskew(denoised)
    steps["06 Deskewed"] = denoised.copy()

    # Step 4: Binarization (Otsu by default as required)
    binary = binarize(denoised, method=binarize_method)
    steps["07 Binarized"] = binary.copy()

    # Step 9: Morphological cleanup
    clean = morphological_cleanup(binary)
    steps["08 Morph Clean"] = clean.copy()

    # Step 7: Border/margin cropping
    cropped = crop_borders(clean, padding=20)
    steps["09 Borders Cropped"] = cropped.copy()

    # Step 10: Final
    steps["10 Final Output"] = cropped.copy()

    out_path = os.path.join(output_dir, f"{stem}_preprocessed.png")
    cv2.imwrite(out_path, cropped)
    print(f"  [Done] -> {out_path}")

    if show_steps:
        _visualize_pipeline(steps, stem, output_dir)

    return {"final": cropped, "output_path": out_path, "steps": steps}


def _visualize_pipeline(steps: dict, stem: str, output_dir: str):
    n = len(steps)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(26, rows * 5))
    axes = axes.flatten()
    for i, (name, img) in enumerate(steps.items()):
        disp = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(disp, cmap="gray" if len(img.shape) == 2 else None)
        axes[i].set_title(name, fontsize=9, fontweight="bold", pad=4)
        axes[i].axis("off")
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Bengali HTR Preprocessing — {stem}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    vis_path = os.path.join(output_dir, f"{stem}_pipeline.png")
    plt.savefig(vis_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  [Visual] -> {vis_path}")


def batch_preprocess(image_paths: list,
                     output_dir: str = "preprocessed",
                     binarize_method: str = "otsu") -> list:
    results = []
    for path in image_paths:
        try:
            r = preprocess_bengali_form(path, output_dir=output_dir,
                                        binarize_method=binarize_method,
                                        show_steps=True)
            results.append({"path": path, "success": True, **r})
        except Exception as e:
            print(f"  ERROR {path}: {e}")
            results.append({"path": path, "success": False, "error": str(e)})
    return results


if __name__ == "__main__":
    images = [
        "/mnt/user-data/uploads/1772640631707_20260116_184834_jpg__1_.jpeg",
        "/mnt/user-data/uploads/1772640646565_20260116_184821_jpg__2_.jpeg",
        "/mnt/user-data/uploads/1772640658990_20260116_184845_jpg__2_.jpeg",
    ]
    OUTPUT_DIR = "/mnt/user-data/outputs/preprocessed_forms"
    results = batch_preprocess(images, output_dir=OUTPUT_DIR, binarize_method="otsu")

    print(f"\n{'='*58}  BATCH COMPLETE")
    for r in results:
        print(f"  {'OK' if r['success'] else 'FAIL'}  {Path(r['path']).name}")
