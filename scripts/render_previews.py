"""Render PDF pages to carousel-previews/page-N.png (1800 px) and phone-page-N.png (390 px)."""
from pathlib import Path
import fitz  # pymupdf

root = Path(__file__).resolve().parents[1]
out = root / "carousel-previews"
out.mkdir(exist_ok=True)
doc = fitz.open(root / "qwen_neuron_linkedin_carousel.pdf")
for i, page in enumerate(doc, 1):
    page.get_pixmap(matrix=fitz.Matrix(1800 / page.rect.width, 1800 / page.rect.width)).save(out / f"page-{i}.png")
    page.get_pixmap(matrix=fitz.Matrix(390 / page.rect.width, 390 / page.rect.width)).save(out / f"phone-page-{i}.png")
