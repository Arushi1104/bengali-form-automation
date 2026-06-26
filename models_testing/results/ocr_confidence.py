"""
Confidence Score Extractor
================================
Outputs two CSVs:
  1. ocr_confidence.csv     — per image, per model, per config
  2. ocr_confidence_avg.csv — avg confidence per model across all images (diff for raw and preprocessed for comparison)

Run from project root:
  python models_testing/results/ocr_confidence.py
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_call_stack_level"] = "0"

import json
import csv
import torch
import pytesseract
from PIL import Image
from pathlib import Path
from collections import defaultdict

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

RESULTS_DIR = Path(__file__).parent
JSON_FILE   = RESULTS_DIR / "ocr_results.json"
CSV_FILE    = RESULTS_DIR / "ocr_confidence.csv"
AVG_FILE    = RESULTS_DIR / "ocr_confidence_avg.csv"

with open(JSON_FILE, encoding="utf-8") as f:
    data = json.load(f)


def tesseract_confidence(image_path, lang, config=""):
    img = Image.open(image_path)
    df = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DATAFRAME)
    df = df[df["conf"] > 0]
    return round(float(df["conf"].mean()), 2) if not df.empty else 0.0


def paddleocr_confidence(result):
    lines = result.get("lines", [])
    if not lines:
        return 0.0
    return round(sum(l["confidence"] for l in lines) / len(lines), 3)


def trocr_confidence(image_path):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-printed")
    model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-large-printed",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True
    ).float().to("cpu").eval()

    img = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=img, return_tensors="pt").pixel_values

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            max_new_tokens=50,
            output_scores=True,
            return_dict_in_generate=True
        )

    scores = torch.stack(outputs.scores, dim=1)
    probs = torch.softmax(scores, dim=-1)
    token_ids = outputs.sequences[:, 1:]
    token_confs = probs[0, range(token_ids.shape[1]), token_ids[0]].tolist()
    avg_conf = round(sum(token_confs) / len(token_confs) * 100, 2) if token_confs else 0.0
    return avg_conf


tesseract_configs = {
    "ben_only": ("ben",     ""),
    "ben_eng":  ("ben+eng", ""),
    "psm_3":    ("ben+eng", "--psm 3"),
    "psm_6":    ("ben+eng", "--psm 6"),
    "psm_11":   ("ben+eng", "--psm 11"),
}

rows = []
model_scores = defaultdict(list)

for key, result in data.items():
    image_path = result["image"]
    image_name = Path(image_path).name
    img_type   = result["type"]

    # Tesseract
    print(f"  [Tesseract] {image_name}...")
    for config_name, (lang, cfg) in tesseract_configs.items():
        try:
            conf = tesseract_confidence(image_path, lang, cfg)
        except Exception:
            conf = 0.0
        rows.append([image_name, img_type, "Tesseract", config_name, conf])
        model_scores[f"Tesseract_{config_name}_{img_type}"].append(conf)

    # PaddleOCR
    if "paddleocr" in result:
        p = result["paddleocr"]
        conf = 0.0 if "skipped" in p else paddleocr_confidence(p)
        rows.append([image_name, img_type, "PaddleOCR", "default", conf])
        model_scores[f"PaddleOCR_default_{img_type}"].append(conf)

    # TrOCR
    if "trocr" in result:
        print(f"  [TrOCR] {image_name}...")
        try:
            conf = trocr_confidence(image_path)
        except Exception:
            conf = 0.0
        rows.append([image_name, img_type, "TrOCR", "trocr-large-printed", conf])
        model_scores[f"TrOCR_trocr-large-printed_{img_type}"].append(conf)

# Save per-image CSV
with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "type", "model", "config", "avg_confidence"])
    writer.writerows(rows)

# Save average summary CSV
avg_rows = []
for model_key, scores in model_scores.items():
    parts = model_key.split("_")
    img_type = parts[-1]
    config   = parts[-2]
    model    = "_".join(parts[:-2])
    avg      = round(sum(scores) / len(scores), 2)
    avg_rows.append([model, config, img_type, avg])

avg_rows.sort(key=lambda x: (x[2], x[0], x[1]))

with open(AVG_FILE, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "config", "type", "avg_confidence_across_images"])
    writer.writerows(avg_rows)

print(f"\nDone!")
print(f"  Per image : {CSV_FILE}")
print(f"  Summary   : {AVG_FILE}")