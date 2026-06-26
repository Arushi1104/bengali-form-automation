# Bengali OCR Preprocessing Pipeline

A full preprocessing pipeline designed for **Bengali handwritten and form-based document images** before running OCR or HTR models.

The pipeline improves image quality by correcting skew, removing noise, enhancing contrast, and preparing the image for accurate text recognition.

---

# Project Objective

This project prepares Bengali document images for OCR models by applying a sequence of preprocessing techniques to improve recognition accuracy.

The preprocessing pipeline helps handle common issues in scanned or phone-captured documents such as:

* tilted scans
* uneven lighting
* background noise
* low resolution
* large margins
* inconsistent ink intensity

---

# Preprocessing Pipeline

The script applies the following steps:

1. **Image Loading & Quality Assessment**
   * Measures blur using Laplacian variance.

2. **Shadow Removal**
   * Removes uneven lighting caused by phone cameras.

3. **Contrast Enhancement**
   * CLAHE improves faint handwritten strokes.

4. **Denoising**
   * Non-Local Means removes noise while preserving edges.

5. **Resolution Normalization**
   * Upscales images to minimum 1400px height (~300 DPI equivalent).

6. **Deskewing**
   * Detects and corrects tilted document scans.

7. **Binarization**
   * Converts grayscale image to black and white.
   * Supports:
     * Otsu thresholding
     * Adaptive Gaussian thresholding
     * Sauvola thresholding

8. **Morphological Cleanup**
   * Removes small noise particles and fills small gaps in strokes.

9. **Border / Margin Cropping**
   * Removes large whitespace and background areas.

10. **HTR Line Normalization**
    * Normalizes line height for neural OCR models.

---

# Pipeline Overview

```
Input Image
     ↓
Shadow Removal
     ↓
Contrast Enhancement (CLAHE)
     ↓
Denoising
     ↓
Resolution Check
     ↓
Deskewing
     ↓
Binarization
     ↓
Morphological Cleanup
     ↓
Border Cropping
     ↓
Final Preprocessed Image
```

---

# Installation

Install the required Python libraries:

```
pip install opencv-python scikit-image pillow numpy matplotlib
pip install easyocr google-cloud-vision transformers torch
pip install pytesseract paddlepaddle==2.6.2
```

For Tesseract (Bengali language pack):
```
sudo apt-get install tesseract-ocr tesseract-ocr-ben
```

---

# How to Run

Edit the image paths inside the script:

```python
images = [
    "image1.jpg",
    "image2.jpg",
    "image3.jpg"
]
```

Then run:

```
python bengali_ocr_preprocessing.py
```

---

# Output

The pipeline generates:

* **Preprocessed images**
* **Step-by-step visual pipeline images**

Example outputs:

```
preprocessed/
    form1_preprocessed.png
    form1_pipeline.png
```

---

# Batch Processing

The script supports processing multiple images automatically using:

```python
batch_preprocess(image_paths)
```

---

# Libraries Used

* OpenCV
* NumPy
* scikit-image
* Pillow
* Matplotlib

---

# OCR Models Evaluated

All 6 models were tested on both **raw** and **preprocessed** versions of 3 Bengali medical forms captured via phone camera.

## Odd-Numbered Models (Baseline Group)

| Model | Language | Platform | Status |
|-------|----------|----------|--------|
| Tesseract (3.1) | ben+eng | Windows CPU | ✅ Works |
| PaddleOCR (3.3) | en | Windows CPU | ✅ Works (`paddlepaddle==2.6.2`, `numpy==1.26.4`, `enable_mkldnn=False`) |
| TrOCR (3.5) | en | Windows CPU | ✅ Works (`transformers==4.38.0`) |

## Even-Numbered Models (Main Group)

| Model | Language | Platform | Status |
|-------|----------|----------|--------|
| EasyOCR (3.2) | bn+en | Colab CPU | ✅ Works |
| Google Cloud Vision (3.4) | bn+en | REST API | ✅ Works (API key required, Vision API must be enabled) |
| LayoutLMv3 (3.6) | en only | Colab CPU | ⚠️ Partial (see failure analysis below) |

---

# Evaluation Results

## Odd-Numbered Models — Confidence Scores (0–100 scale unless noted)

| Model | Config | Version | Avg Confidence |
|-------|--------|---------|----------------|
| Tesseract | ben+eng | Raw | 57.50 |
| Tesseract | ben only | Raw | 58.82 |
| Tesseract | psm_3 | Raw | 57.50 |
| Tesseract | psm_6 | Raw | 41.27 |
| Tesseract | psm_11 | Raw | 45.48 |
| PaddleOCR | default | Raw | 0.66 *(0–1 scale)* |
| TrOCR | trocr-large-printed | Raw | 41.46 |
| Tesseract | ben+eng | Preprocessed | 68.82 |
| Tesseract | ben only | Preprocessed | 68.66 |
| Tesseract | psm_3 | Preprocessed | 68.82 |
| Tesseract | psm_6 | Preprocessed | 43.71 |
| Tesseract | psm_11 | Preprocessed | 45.39 |
| PaddleOCR | default | Preprocessed | 0.65 *(0–1 scale)* |
| TrOCR | trocr-large-printed | Preprocessed | 45.40 |

## Even-Numbered Models — Regions, Confidence & Bengali Ratio (across 3 images)

| Model | Version | Image | Regions | Avg Conf | Bengali Ratio | Runtime (s) |
|-------|---------|-------|---------|----------|---------------|-------------|
| EasyOCR | Original | 184821 | 142 | 0.325 | 0.522 | 247.5 |
| EasyOCR | Preprocessed | 184821 | 105 | 0.255 | 0.789 | 239.9 |
| EasyOCR | Original | 184834 | 114 | 0.294 | 0.594 | 207.3 |
| EasyOCR | Preprocessed | 184834 | 89 | 0.192 | 0.912 | 193.9 |
| EasyOCR | Original | 184845 | 96 | 0.269 | 0.527 | 208.3 |
| EasyOCR | Preprocessed | 184845 | 41 | 0.115 | 0.878 | 201.2 |
| GoogleVision | Original | 184821 | 375 | 0.944 | 0.781 | 0.6 |
| GoogleVision | Preprocessed | 184821 | 367 | 0.901 | 0.772 | 0.6 |
| GoogleVision | Original | 184834 | 305 | 0.931 | 0.903 | 0.5 |
| GoogleVision | Preprocessed | 184834 | 264 | 0.851 | 0.934 | 0.6 |
| GoogleVision | Original | 184845 | 291 | 0.947 | 0.915 | 0.6 |
| GoogleVision | Preprocessed | 184845 | 275 | 0.882 | 0.896 | 0.5 |
| LayoutLMv3 | Original | 184821 | 450 | 0.862 | 0.000 | 17.3 |
| LayoutLMv3 | Preprocessed | 184821 | 249 | 0.759 | 0.000 | 13.1 |
| LayoutLMv3 | Original | 184834 | 250 | 0.928 | 0.000 | 14.7 |
| LayoutLMv3 | Preprocessed | 184834 | 131 | 0.870 | 0.000 | 11.2 |
| LayoutLMv3 | Original | 184845 | 510 | 0.988 | 0.000 | 21.8 |
| LayoutLMv3 | Preprocessed | 184845 | 451 | 0.889 | 0.000 | 14.3 |

---

# Preprocessing Impact Analysis

## Key Finding: Preprocessing Effect is Model-Architecture Dependent

External preprocessing does **not** universally improve OCR results. Its impact varies significantly depending on whether the model has built-in image handling capabilities.

### Models that benefited from preprocessing

**Tesseract** showed the clearest gain: average confidence rose from 57.5 → 68.8 (+11 points) with `ben+eng` config. As a traditional rule-based OCR engine with no internal noise handling, Tesseract depends entirely on clean binary input. Binarization, deskewing, and denoising directly compensate for its lack of internal preprocessing.

**TrOCR** showed a small but consistent gain (41.5 → 45.4). The model is pretrained on clean printed documents, so cleaner input marginally helps alignment with its training distribution.

**EasyOCR** showed a major improvement in Bengali character ratio (0.52 → 0.79–0.91 across all images), meaning preprocessing significantly improved its ability to correctly identify Bengali script, even though region count dropped. Fewer but more accurate detections is a better outcome.

### Models that were degraded by preprocessing

**Google Cloud Vision** showed consistent confidence drops after preprocessing across all 3 images:

| Image | Original Conf | Preprocessed Conf | Δ |
|-------|--------------|-------------------|---|
| 184821 | 0.944 | 0.901 | −0.043 |
| 184834 | 0.931 | 0.851 | −0.080 |
| 184845 | 0.947 | 0.882 | −0.065 |

Region count also dropped (375→367, 305→264, 291→275).

**LayoutLMv3** lost tokens after preprocessing (450→249, 250→131, 510→451) because its internal Tesseract OCR step performs worse on binarized images than on natural photos.

**PaddleOCR** showed effectively no change (0.66 → 0.65), suggesting its internal pipeline already handles the same corrections our external pipeline applies.

---

## Why Built-in Preprocessing Models Are Degraded by External Preprocessing

> **For models with built-in preprocessing, applying external preprocessing tends to reduce performance because information is irreversibly lost during the transformation.**

Modern cloud-scale and transformer-based OCR models (Google Vision, PaddleOCR) are trained on hundreds of millions of raw, noisy, real-world document images. Their internal pipelines learn to:

- Extract text from gradient lighting and shadows
- Handle mild skew through spatial attention mechanisms
- Use subtle ink density variation to distinguish strokes
- Leverage colour and texture cues for script identification

When external preprocessing is applied first — particularly **binarization** — this information is permanently discarded:

- Pixel intensity gradients → reduced to 0 or 255 only
- Shadow gradients → flattened (these helped the model estimate page orientation)
- Ink density variation → lost (helped distinguish heavy vs light strokes)
- Colour information → removed entirely

The model then receives a degraded version of the image that falls outside its training distribution. It was never trained on perfectly binarized images — it was trained on raw photos. The result is lower confidence and fewer detected regions.

This is analogous to over-correcting audio before feeding it to a noise-cancelling model: the model expected to do the noise cancellation itself, and removing the noise first leaves it with a signal it doesn't recognise as well.

---

## Recommendation: Model-Specific Preprocessing Strategy

| Model | Recommended Input | Reason |
|-------|------------------|--------|
| Tesseract | Fully preprocessed | No internal handling; needs clean binary |
| EasyOCR | Preprocessed (skip aggressive binarization) | Benefits from denoising + deskew, but retains grayscale |
| TrOCR | Lightly preprocessed | Minor gain; avoid binarization |
| Google Cloud Vision | Raw original image | Built-in handling outperforms external pipeline |
| PaddleOCR | Raw or lightly preprocessed | Internal pipeline equivalent to external one |
| LayoutLMv3 | Raw original image | Tesseract (internal) needs photo contrast |

---

# LayoutLMv3 — Documented Failure Analysis

LayoutLMv3 is pretrained exclusively on English documents (IIT-CDIP, DocVQA datasets).

| Metric | Value |
|--------|-------|
| Tesseract version used internally | 4.1.1 LSTM |
| Bengali language pack | Installed (`ben`) |
| Tokens detected per image (original) | 450 / 250 / 510 |
| Tokens detected per image (preprocessed) | 249 / 131 / 451 |
| Bengali character ratio | 0.000 across all runs |
| [UNK] ratio | 0% — misleading (see below) |

**Why UNK ratio is 0% but Bengali ratio is also 0%:**
Tesseract discards Bengali characters it cannot confidently segment before they reach LayoutLMv3. The model never sees the Bengali text — it was dropped upstream by Tesseract, not tokenized as [UNK]. The 0% UNK rate reflects only the English/numeric tokens that survived, not the full document content.

**What still works:** Spatial layout detection. LayoutLMv3 correctly identifies field boundaries, column structure, and document zones on the tokens it does receive — this is cross-lingual because it learns positions, not language semantics.

**Recommended fix for future work:** Replace `apply_ocr=True` with EasyOCR-derived bounding boxes fed directly into LayoutLMv3. EasyOCR found 41–142 regions on the same images where Tesseract found only 2–22 before token reconstruction.

---

# No-Reference Evaluation Strategy

Since no ground truth transcriptions are available, 6 proxy metrics were used:

| # | Metric | Formula | What It Catches |
|---|--------|---------|-----------------|
| 1 | Mean Confidence | avg(softmax scores) | Model's own certainty |
| 2 | Bengali Char Ratio | Bengali chars / total chars | Is output actually Bengali? |
| 3 | Cross-Model Jaccard | \|A∩B\| / \|A∪B\| | Word-level agreement between models |
| 4 | Word Count CV | std / mean of word counts | Do models agree on text volume? |
| 5 | Confidence Std Dev | std(region confidences) | Which regions are uncertain? |
| 6 | Type-Token Ratio | unique words / total words | Detects hallucination/repetition loops |

**Consensus words** — the intersection of all model outputs — represent the highest-reliability subset of recognized text without any ground truth.

---

# Future Improvements

* Model-specific preprocessing pipelines per OCR engine
* EasyOCR bounding boxes fed into LayoutLMv3 (bypass Tesseract)
* Layout detection for form fields and checkboxes
* Table structure extraction
* Fine-tuned Bengali TrOCR / LayoutLMv3 model
* Handwritten text recognition integration

---

# Author

Developed for the **Bengali Form Automation project** to evaluate OCR performance on Bengali forms.
