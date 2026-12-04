from __future__ import annotations

import random
import re
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
_PAGE_HINT = re.compile(r"(?:^|[^a-z])(?:page|pg|p)[\s_\-]*0*([1-9])(?![0-9])", re.I)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def order_pages(paths: list[Path]) -> list[Path]:
    hints = {}
    for p in paths:
        m = _PAGE_HINT.search(p.stem)
        if m:
            hints[p] = int(m.group(1))
    if len(hints) == len(paths) and len(set(hints.values())) == len(paths):
        return sorted(paths, key=lambda p: hints[p])
    return sorted(paths, key=lambda p: natural_key(p.name))


def find_page_files(folder: str | Path, pdf_cache: str | Path | None = None, pdf_dpi: int = 200) -> list[Path]:
    folder = Path(folder)
    imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if imgs:
        return order_pages(imgs)
    pdfs = sorted((p for p in folder.iterdir() if p.suffix.lower() == ".pdf"), key=lambda p: natural_key(p.name))
    if not pdfs:
        return []
    try:
        from pdf2image import convert_from_path
    except ImportError as e:
        raise RuntimeError(f"{folder} holds PDFs; install pdf2image + poppler to read them") from e
    out_dir = Path(pdf_cache or folder / "_pages")
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[Path] = []
    for pdf in pdfs:
        for i, im in enumerate(convert_from_path(str(pdf), dpi=pdf_dpi), start=1):
            dst = out_dir / f"{pdf.stem}_page_{i}.png"
            if not dst.exists():
                im.convert("RGB").save(dst)
            pages.append(dst)
    return pages


def load_image(path: str | Path, exif_transpose: bool = True, autocontrast: bool = False,
               max_side: int | None = None) -> Image.Image:
    img = Image.open(path)
    if exif_transpose:
        img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if autocontrast:
        img = ImageOps.autocontrast(img, cutoff=1)
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    return img


def augment(img: Image.Image, rng: random.Random, strength: float = 1.0) -> Image.Image:
    if strength <= 0:
        return img
    w, h = img.size
    if rng.random() < 0.8:
        angle = rng.uniform(-2.5, 2.5) * strength
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        s = 1 + rng.uniform(-0.04, 0.04) * strength
        nw, nh = int(w * s), int(h * s)
        img2 = img.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        dx = rng.randint(min(0, w - nw), max(0, w - nw))
        dy = rng.randint(min(0, h - nh), max(0, h - nh))
        canvas.paste(img2, (dx, dy))
        img = canvas
    if rng.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-0.2, 0.2) * strength)
        img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-0.2, 0.2) * strength)
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.9) * strength))
    return img
