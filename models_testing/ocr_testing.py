"""
Bengali OCR Testing Pipeline
=============================
Models Tested:
  1. Tesseract OCR (with Bengali language pack)
  3. PaddleOCR 2.7.3 (paddlepaddle==2.6.2, numpy==1.26.4)
  5. TrOCR (Microsoft HuggingFace)

Config:
  Python  : 3.10.11
  Torch   : 2.10.0+cpu (CPU only, no CUDA)
  Platform: Windows 64-bit

Runs on both RAW and PREPROCESSED images.
Saves results to: models_testing/results/ocr_results.json
"""

import os
import sys
import time
import json
import warnings
warnings.filterwarnings("ignore")

# ── Must set BEFORE any paddle import ────────────────────────────────
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_call_stack_level"] = "0"

import torch
import pytesseract
from PIL import Image
from pathlib import Path

# ── Tesseract path ────────────────────────────────────────────────────
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ── Folders ───────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).parent
RAW_DIR          = BASE_DIR / "images"
PREPROCESSED_DIR = BASE_DIR / "preprocessed_images"
RESULTS_DIR      = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Import preprocessing function ────────────────────────────────────
sys.path.insert(0, str(BASE_DIR.parent))
from bengali_ocr_preprocessing import preprocess_bengali_form


# ══════════════════════════════════════════════════════════════════════
# STEP 0 — Preprocessing
# ══════════════════════════════════════════════════════════════════════
def run_preprocessing():
    print("\n" + "="*60)
    print("  STEP 0: Preprocessing Raw Images")
    print("="*60)
    images = sorted(
        list(RAW_DIR.glob("*.jpg")) +
        list(RAW_DIR.glob("*.jpeg")) +
        list(RAW_DIR.glob("*.png"))
    )
    for img_path in images:
        out = PREPROCESSED_DIR / f"{img_path.stem}_preprocessed.png"
        if out.exists():
            print(f"  [Skip] Already preprocessed: {img_path.name}")
            continue
        print(f"  [Processing] {img_path.name}")
        preprocess_bengali_form(str(img_path), output_dir=str(PREPROCESSED_DIR), show_steps=False)
    print("  Done!\n")


# ══════════════════════════════════════════════════════════════════════
# MODEL 1 — Tesseract OCR
# ══════════════════════════════════════════════════════════════════════
def run_tesseract(image_path: str) -> dict:
    img = Image.open(image_path)
    results = {}

    configs = {
        "ben_only": {"lang": "ben",     "config": ""},
        "ben_eng":  {"lang": "ben+eng", "config": ""},
        "psm_3":    {"lang": "ben+eng", "config": "--psm 3"},
        "psm_6":    {"lang": "ben+eng", "config": "--psm 6"},
        "psm_11":   {"lang": "ben+eng", "config": "--psm 11"},
    }

    for name, cfg in configs.items():
        try:
            start = time.time()
            text = pytesseract.image_to_string(img, lang=cfg["lang"], config=cfg["config"])
            results[name] = {
                "text": text.strip(),
                "time_sec": round(time.time() - start, 2)
            }
        except Exception as e:
            results[name] = {"error": str(e)}

    return results


# ══════════════════════════════════════════════════════════════════════
# MODEL 3 — PaddleOCR (paddlepaddle==2.6.2, numpy==1.26.4)
# ══════════════════════════════════════════════════════════════════════
def run_paddleocr(image_path: str) -> dict:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        use_gpu=False,
        show_log=False,
        enable_mkldnn=False
    )

    start = time.time()
    raw = ocr.ocr(image_path, cls=True)
    elapsed = round(time.time() - start, 2)

    lines = []
    if raw and raw[0]:
        for line in raw[0]:
            box, (text, conf) = line
            lines.append({
                "text": text,
                "confidence": round(float(conf), 3),
                "bounding_box": [[round(float(p), 1) for p in pt] for pt in box]
            })

    return {
        "text": " ".join([l["text"] for l in lines]),
        "lines": lines,
        "time_sec": elapsed
    }


# ══════════════════════════════════════════════════════════════════════
# MODEL 5 — TrOCR (Microsoft)
# ══════════════════════════════════════════════════════════════════════
def run_trocr(image_path: str) -> dict:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    print("    [TrOCR] Loading model...")

    processor = TrOCRProcessor.from_pretrained(
        "microsoft/trocr-large-printed"
    )

    model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-large-printed",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True
    )

    model = model.float()
    model.to("cpu")
    model.eval()

    img = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=img, return_tensors="pt").pixel_values.to("cpu")

    start = time.time()
    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=50
        )
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    elapsed = round(time.time() - start, 2)

    return {
        "text": text.strip(),
        "time_sec": elapsed,
        "note": "TrOCR trained on English printed text only. Bengali support is very limited."
    }


# ══════════════════════════════════════════════════════════════════════
# MASTER RUNNER
# ══════════════════════════════════════════════════════════════════════
def run_all_models():
    raw_images  = sorted(list(RAW_DIR.glob("*.jpg")) + list(RAW_DIR.glob("*.jpeg")))
    prep_images = sorted(PREPROCESSED_DIR.glob("*_preprocessed.png"))

    all_results = {}

    for img_type, image_list in [("raw", raw_images), ("preprocessed", prep_images)]:
        print(f"\n{'='*60}")
        print(f"  Running on: {img_type.upper()} images")
        print(f"{'='*60}")

        for img_path in image_list:
            img_name = img_path.stem
            print(f"\n  Image: {img_path.name}")
            key = f"{img_type}__{img_name}"
            all_results[key] = {"image": str(img_path), "type": img_type}

            # Tesseract
            print("    [1] Running Tesseract...")
            try:
                all_results[key]["tesseract"] = run_tesseract(str(img_path))
                print("       Done!")
            except Exception as e:
                all_results[key]["tesseract"] = {"error": str(e)}
                print(f"       ERROR: {e}")

            # PaddleOCR
            print("    [3] Running PaddleOCR...")
            try:
                all_results[key]["paddleocr"] = run_paddleocr(str(img_path))
                print(f"       Done! Time: {all_results[key]['paddleocr']['time_sec']}s")
            except Exception as e:
                all_results[key]["paddleocr"] = {"error": str(e)}
                print(f"       ERROR: {e}")

            # TrOCR
            print("    [5] Running TrOCR...")
            try:
                all_results[key]["trocr"] = run_trocr(str(img_path))
                print(f"       Done! Time: {all_results[key]['trocr']['time_sec']}s")
            except Exception as e:
                all_results[key]["trocr"] = {"error": str(e)}
                print(f"       ERROR: {e}")

    # Save JSON
    out_file = RESULTS_DIR / "ocr_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n\n{'='*60}")
    print(f"  ALL DONE!")
    print(f"  Results saved to: {out_file}")
    print(f"{'='*60}\n")

    return all_results


# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    run_preprocessing()
    run_all_models()