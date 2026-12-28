"""OCR every scanned PDF in data/pdfs with Tesseract.

For each input PDF it writes:
  output/text/<name>.txt    plain text, one "=== Page N ===" block per page (for the RAG step)
  output/pdf/<name>_ocr.pdf a new PDF containing the extracted text

Usage:
  python extract.py
  python extract.py --dpi 400 --psm 6
"""

import argparse
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np
import pytesseract
from pytesseract import Output

from cleanup import OcrCleaner, build_vocab, join_tokens

# Windows: point pytesseract at the Tesseract binary if it is not on PATH.
TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if TESSERACT_EXE.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

DATA_DIR = Path("data/pdfs")
OUT_TEXT = Path("output/text")
OUT_PDF = Path("output/pdf")


def page_to_image(page: fitz.Page, dpi: int) -> np.ndarray:
    """Render a PDF page to a grayscale numpy image."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def preprocess(gray: np.ndarray) -> np.ndarray:
    """Light cleanup that usually helps Tesseract on scans."""
    gray = cv2.medianBlur(gray, 3)  # remove scanner speckle
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# ---------------------------------------------------------------------------
# Layout-preserving OCR
# ---------------------------------------------------------------------------

@dataclass
class Word:
    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float = 0.0

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def cy(self) -> float:
        return self.top + self.height / 2


def ocr_words(img: np.ndarray, psm: int, lang: str) -> list[Word]:
    """Run Tesseract and return every recognised word with its bounding box."""
    config = f"--oem 1 --psm {psm}"
    d = pytesseract.image_to_data(img, lang=lang, config=config, output_type=Output.DICT)
    words = []
    for i, text in enumerate(d["text"]):
        text = text.strip()
        conf = float(d["conf"][i])
        if not text or conf < 0:
            continue
        # Ruled notebook lines often come back as stray "|", "_" or "—" tokens.
        if conf < 40 and not any(c.isalnum() for c in text):
            continue
        words.append(Word(text, d["left"][i], d["top"][i], d["width"][i], d["height"][i], conf))
    return words


def group_lines(words: list[Word]) -> list[list[Word]]:
    """Group words into visual lines using their vertical centres."""
    if not words:
        return []
    med_h = float(np.median([w.height for w in words]))
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.cy):
        for line in lines:
            line_cy = np.mean([x.cy for x in line])
            if abs(w.cy - line_cy) < 0.6 * med_h:
                line.append(w)
                break
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w.left)
    lines.sort(key=lambda line: np.mean([w.cy for w in line]))
    return lines


def split_cells(line: list[Word], gap: float) -> list[list[Word]]:
    """Split a line into cells wherever the horizontal gap between words is large."""
    cells = [[line[0]]]
    for prev, w in zip(line, line[1:]):
        if w.left - prev.right > gap:
            cells.append([w])
        else:
            cells[-1].append(w)
    return cells


def render_table(rows: list[list[list[Word]]], tol: float) -> list[str]:
    """Align table cells into columns using their x positions."""
    # Find column anchors by clustering the left edge of every cell.
    lefts = sorted(cell[0].left for row in rows for cell in row)
    anchors: list[list[int]] = [[lefts[0]]]
    for x in lefts[1:]:
        if x - np.mean(anchors[-1]) < tol:
            anchors[-1].append(x)
        else:
            anchors.append([x])
    # Use the leftmost x in each cluster: handwriting drifts, and a word that
    # starts at or right of a column's left edge belongs to that column.
    cols = [float(min(a)) for a in anchors]
    slack = tol / 3

    grid = []
    for row in rows:
        cells: list[list[str]] = [[] for _ in cols]
        # Place each word (not each cell) so that columns written close
        # together, e.g. "Water pump" | "Seal repair", are still separated.
        for w in (w for cell in row for w in cell):
            j = max((k for k, c in enumerate(cols) if c <= w.left + slack), default=0)
            cells[j].append(w.text)
        grid.append([join_tokens(c) for c in cells])

    widths = [max(len(r[j]) for r in grid) for j in range(len(cols))]
    return ["    ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in grid]


def layout_text(words: list[Word], cleaner: OcrCleaner | None = None) -> str:
    """Rebuild page text: prose stays as lines, tables keep their columns.

    If a cleaner is given, each line's words are corrected *before* the layout
    is built, so table columns are sized to the corrected text."""
    lines = group_lines(words)
    if not lines:
        return ""
    if cleaner is not None:
        lines = [
            [replace(w, text=t) for w, t in
             zip(line, cleaner.clean_line([w.text for w in line], [w.conf for w in line]))]
            for line in lines
        ]
    med_h = float(np.median([w.height for w in words]))
    cell_gap = 1.5 * med_h  # gap that separates table columns, not words
    rows = [split_cells(line, cell_gap) for line in lines]

    # A table is a run of >=2 consecutive lines that each have >=2 cells,
    # with at least one line having >=3 cells.
    out: list[str] = []
    i = 0
    while i < len(rows):
        j = i
        while j < len(rows) and len(rows[j]) >= 2:
            j += 1
        block = rows[i:j]
        if len(block) >= 2 and max(len(r) for r in block) >= 3:
            if out and out[-1] != "":
                out.append("")
            out.extend(render_table(block, tol=3 * med_h))
            out.append("")
            i = j
            continue
        row = rows[i]
        out.append("  ".join(join_tokens(w.text for w in cell) for cell in row))
        i += 1

    # Blank line between paragraphs (large vertical gap between lines).
    centres = [np.mean([w.cy for w in line]) for line in lines]
    spacing = np.median(np.diff(centres)) if len(centres) > 1 else med_h
    return "\n".join(_add_paragraph_breaks(out, centres, spacing)).strip()


def _add_paragraph_breaks(out, centres, spacing):
    """Insert blank lines where the vertical gap between text lines is large."""
    # `out` already has blank lines around tables; add breaks between prose
    # lines whose vertical gap is much larger than the usual line spacing.
    gaps = {idx + 1 for idx, g in enumerate(np.diff(centres)) if g > 1.6 * spacing}
    result, line_idx = [], 0
    for text in out:
        if text == "":
            if result and result[-1] != "":
                result.append("")
            continue
        if line_idx in gaps and result and result[-1] != "":
            result.append("")
        result.append(text)
        line_idx += 1
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_text_pdf(pages_text: list[str], title: str, out_path: Path) -> None:
    """Write the extracted text into an A4 PDF with a monospace font,
    so table columns stay aligned exactly as in the .txt file."""
    doc = fitz.open()
    width, height = fitz.paper_size("a4")
    margin = 40
    usable = width - 2 * margin

    for i, text in enumerate(pages_text, start=1):
        lines = [f"{title} - page {i}", ""]
        for raw in text.splitlines():
            # Only wrap very long prose lines; never wrap table rows.
            lines.extend(textwrap.wrap(raw, 110) if len(raw) > 110 else [raw])
        longest = max(len(line) for line in lines)
        # Courier glyphs are 0.6 x font size wide: shrink the font to fit the widest line.
        font_size = min(11.0, usable / (0.6 * max(longest, 1)))
        line_h = font_size * 1.35

        page = doc.new_page(width=width, height=height)
        y = margin + font_size
        for line in lines:
            if y > height - margin:
                page = doc.new_page(width=width, height=height)
                y = margin + font_size
            page.insert_text((margin, y), line, fontsize=font_size, fontname="cour")
            y += line_h

    doc.save(out_path)
    doc.close()


def ocr_pdf(pdf_path: Path, dpi: int, psm: int, lang: str) -> list[list[Word]]:
    """OCR every page of a PDF; returns the words of each page."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pages.append(ocr_words(preprocess(page_to_image(page, dpi)), psm, lang))
    return pages


def write_outputs(stem: str, pages_text: list[str]) -> None:
    txt = "\n\n".join(f"=== Page {i} ===\n{t}" for i, t in enumerate(pages_text, start=1))
    (OUT_TEXT / f"{stem}.txt").write_text(txt, encoding="utf-8")
    write_text_pdf(pages_text, stem, OUT_PDF / f"{stem}_ocr.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR scanned PDFs with Tesseract")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--psm", type=int, default=4, help="Tesseract page segmentation mode (4 = columns of variable-size text)")
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--no-clean", action="store_true", help="skip the post-OCR cleanup step")
    args = parser.parse_args()

    OUT_TEXT.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {DATA_DIR.resolve()}")

    # Pass 1: OCR everything (the cleanup vocabulary is built from all documents).
    ocr: dict[str, list[list[Word]]] = {}
    for pdf_path in pdfs:
        print(f"OCR {pdf_path.name}")
        ocr[pdf_path.stem] = ocr_pdf(pdf_path, args.dpi, args.psm, args.lang)

    vocab = build_vocab((w.text, w.conf) for pages in ocr.values() for page in pages for w in page)

    # Pass 2: clean, rebuild the layout and write the outputs.
    log_lines = []
    for stem, pages in ocr.items():
        cleaner = None if args.no_clean else OcrCleaner(vocab)
        pages_text = [layout_text(words, cleaner) for words in pages]
        write_outputs(stem, pages_text)
        if cleaner:
            print(f"  {stem}: {len(cleaner.corrections)} corrections")
            log_lines.append(f"## {stem}")
            log_lines += [f"{old!r} -> {new!r}" for old, new in cleaner.corrections]
            log_lines.append("")

    if log_lines:
        (Path("output") / "corrections.log").write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nDone. Text in {OUT_TEXT}/, PDFs in {OUT_PDF}/, changes in output/corrections.log")


if __name__ == "__main__":
    main()
