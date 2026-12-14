"""Competition context reader (Phase 19.2).

Reads the competition description from .txt/.md files, text PDFs and, when
the optional OCR packages are installed, from screenshot PDFs and images:

  text PDF       pypdf (optional) - page text as is
  image PDF/PNG  pypdfium2 + rapidocr_onnxruntime (optional, ``pip install
                 pypdfium2 rapidocr_onnxruntime``); dark pages are inverted
                 before OCR

When a page has no text and OCR is not available the page is reported in
``missing_pages`` and the caller asks the user to paste the text into a .md
file. OCR output often loses spaces (``SubmissiondinilaidenganMacroF1``), so
the fact extraction below matches identifiers on a space-free copy too.

``extract_facts`` is deterministic: it looks for column/table/file names that
really exist in the data map, metric names from a fixed list and target
values from the train sample. These facts are given to the language model as
evidence and are used to check its answers.
"""

import re
from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from pathlib import Path

from src.task_intelligence.textclean import norm, respace


TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_PAGE_CHARS = 20
OCR_SCALE = 4              # scale 2-3 dropped lines and spaces on the Task 1 screenshots

# canonical metric -> (task type, direction, regex on lower-case text without spaces)
METRICS = [
    ("macro_f1", "classification", "maximize", r"macro[-_]?f1|f1[-_]?macro|macroaveragedf1|macro[-_]?averagef1"),
    ("micro_f1", "classification", "maximize", r"micro[-_]?f1|f1[-_]?micro"),
    ("weighted_f1", "classification", "maximize", r"weighted[-_]?f1|f1[-_]?weighted"),
    ("f1", "classification", "maximize", r"f1[-_]?score|\bf1\b"),
    ("roc_auc", "classification", "maximize", r"roc[-_]?auc|auc[-_]?roc|areaunderthe(roc)?curve|\bauc\b"),
    ("pr_auc", "classification", "maximize", r"pr[-_]?auc|averageprecision"),
    ("log_loss", "classification", "minimize", r"log[-_]?loss|logarithmicloss|crossentropy"),
    ("accuracy", "classification", "maximize", r"accuracy|akurasi"),
    ("balanced_accuracy", "classification", "maximize", r"balanced[-_]?accuracy"),
    ("mcc", "classification", "maximize", r"matthews|\bmcc\b"),
    ("qwk", "classification", "maximize", r"quadratic[-_]?weighted[-_]?kappa|\bqwk\b"),
    ("rmsle", "regression", "minimize", r"rmsle|rootmeansquaredlogarithmic"),
    ("rmse", "regression", "minimize", r"rmse|rootmeansquarederror"),
    ("mae", "regression", "minimize", r"\bmae\b|meanabsoluteerror"),
    ("mape", "regression", "minimize", r"\bs?mape\b|meanabsolutepercentage"),
    ("mse", "regression", "minimize", r"\bmse\b|meansquarederror"),
    ("r2", "regression", "maximize", r"\br2\b|r-squared|rsquared|koefisiendeterminasi"),
    ("map_at_k", "ranking", "maximize", r"map@\d+|meanaverageprecision"),
    ("ndcg", "ranking", "maximize", r"ndcg"),
]


@dataclass
class ContextDoc:
    source: str
    method: str
    text: str
    pages: int = 0
    ocr_pages: list = field(default_factory=list)
    missing_pages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def ocr_available():
    return find_spec("rapidocr_onnxruntime") is not None and find_spec("numpy") is not None


def pdf_render_available():
    return find_spec("pypdfium2") is not None


_OCR = None


def _ocr_engine():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


BAND_PX = 700          # OCR detectors shrink big images; tall pages are read in overlapping bands instead
BAND_OVERLAP = 90


def _ocr_array(arr):
    import numpy as np
    arr = np.pad(arr, 60, constant_values=255)   # a white border keeps the first lines of dark screenshots
    result, _ = _ocr_engine()(np.stack([arr] * 3, axis=-1))
    return [(min(p[1] for p in box) - 60, min(p[0] for p in box) - 60, text) for box, text, _c in (result or [])]


def ocr_image(image):
    """OCR one PIL image or numpy array. The page is read whole and in overlapping horizontal bands; lines are
    merged by position and duplicates removed, so a line lost in one pass is usually found in the other."""
    import numpy as np
    arr = np.asarray(image.convert("L") if hasattr(image, "convert") else image)
    if arr.ndim == 3:
        arr = arr.mean(axis=2).astype("uint8")
    if arr.mean() < 128:          # dark theme screenshot -> dark text on light
        arr = 255 - arr
    found = _ocr_array(arr)
    height = arr.shape[0]
    top = 0
    while height > BAND_PX * 1.5 and top < height:
        band = arr[top:top + BAND_PX + BAND_OVERLAP]
        found += [(y + top, x, t) for y, x, t in _ocr_array(band)]
        top += BAND_PX
    found.sort()
    lines, seen = [], []
    for y, x, text in found:
        key = norm(text)
        if len(key) < 3:
            continue
        dup = False
        for ky, kk in seen:
            if abs(ky - y) < 25 and (kk == key or kk in key or key in kk):
                dup = True
                break
        if dup:
            # keep the longer version of the same line
            for i, (ky, kk) in enumerate(seen):
                if abs(ky - y) < 25 and (kk == key or kk in key or key in kk) and len(key) > len(kk):
                    seen[i] = (ky, key)
                    lines[i] = (round(y / 12), x, text)
            continue
        seen.append((y, key))
        lines.append((round(y / 12), x, text))
    lines.sort()
    return respace("\n".join(t for _, _, t in lines))


def _read_pdf(path, use_ocr):
    doc = ContextDoc(source=str(path), method="pdf", text="")
    texts = []
    n = 0
    if find_spec("pypdf") is not None:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        n = len(reader.pages)
        texts = [(p.extract_text() or "") for p in reader.pages]
    elif pdf_render_available():
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        n = len(pdf)
        texts = [pdf[i].get_textpage().get_text_range() for i in range(n)]
    else:
        doc.warnings.append("No PDF reader installed (pip install pypdf). Paste the text into a .md file.")
        return doc
    doc.pages = n
    out = []
    for i, t in enumerate(texts):
        if len(t.strip()) >= MIN_PAGE_CHARS:
            out.append(t)
            continue
        if use_ocr and ocr_available() and pdf_render_available():
            import pypdfium2
            pdf = pypdfium2.PdfDocument(str(path))
            out.append(ocr_image(pdf[i].render(scale=OCR_SCALE).to_pil()))
            doc.ocr_pages.append(i + 1)
        else:
            doc.missing_pages.append(i + 1)
    doc.text = "\n\n".join(out)
    if doc.ocr_pages:
        doc.method = "pdf+ocr"
        doc.warnings.extend(ocr_quality_warnings(doc.text))
        doc.warnings.append(f"Pages {doc.ocr_pages} were read with OCR; spaces and symbols may be lost. "
                            "The text is saved as context.md in the output folder: correct it and pass it as --context "
                            "(OCR is not used for .md/.txt files).")
    if doc.missing_pages:
        doc.warnings.append(f"Pages {doc.missing_pages} contain no text (screenshots?). Install OCR "
                            "(pip install pypdfium2 rapidocr_onnxruntime) or paste the text into a .md file.")
    return doc


def ocr_quality_warnings(text):
    """Cheap signs of a bad OCR result: almost no spaces, or very few lines."""
    out = []
    if len(text) > 200 and text.count(" ") / len(text) < 0.08:
        out.append("The OCR text has almost no spaces. Copy the text from the PDF/source into a .md file and use it "
                   "as --context (OCR is not used for .md files).")
    return out


def read_context(path, use_ocr=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suf = path.suffix.lower()
    if suf in TEXT_SUFFIXES:
        return ContextDoc(source=str(path), method="text", text=path.read_text(encoding="utf-8-sig"), pages=1)
    if suf == ".pdf":
        return _read_pdf(path, use_ocr)
    if suf in IMAGE_SUFFIXES:
        doc = ContextDoc(source=str(path), method="ocr", text="", pages=1)
        if use_ocr and ocr_available():
            from PIL import Image
            doc.text = ocr_image(Image.open(path))
            doc.ocr_pages = [1]
            doc.warnings.append("Read with OCR; spaces and symbols may be lost.")
            doc.warnings.extend(ocr_quality_warnings(doc.text))
        else:
            doc.missing_pages = [1]
            doc.warnings.append("Image needs OCR (pip install rapidocr_onnxruntime) or paste the text into a .md file.")
        return doc
    raise ValueError(f"Unsupported context file: {suf} (use .md, .txt, .pdf or an image)")


def read_contexts(paths, use_ocr=True):
    docs = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.iterdir()):
                if q.suffix.lower() in TEXT_SUFFIXES | IMAGE_SUFFIXES | {".pdf"}:
                    docs.append(read_context(q, use_ocr))
        else:
            docs.append(read_context(p, use_ocr))
    return docs


HEADING = re.compile(r"^\s*(#{1,6}\s+.+|[A-Z][\w ()/&-]{1,40})\s*$")


def split_sections(text, max_chars=1800):
    """Split into (title, body) chunks small enough for a 7B prompt."""
    sections, title, buf = [], "intro", []

    def flush():
        body = "\n".join(buf).strip()
        while body:
            sections.append((title, body[:max_chars]))
            body = body[max_chars:]

    for line in text.splitlines():
        s = line.strip()
        if s and HEADING.match(s) and not s.endswith((".", ",", ":")) and len(s.split()) <= 6:
            flush()
            title, buf = s.lstrip("# ").strip(), []
        else:
            buf.append(line)
    flush()
    return sections


def squash(text):
    return re.sub(r"\s+", "", text.lower())


def _mentioned(name, low, squashed):
    n = name.lower()
    if re.search(r"(?<![a-z0-9_])" + re.escape(n) + r"(?![a-z0-9_])", low):
        return True
    return len(n) >= 6 and n.replace(" ", "") in squashed


def detect_metrics(text):
    sq = squash(text)
    found = []
    for name, task, direction, rx in METRICS:
        if re.search(rx, sq):
            if name == "f1" and any(f[0].endswith("_f1") for f in found):
                continue
            if name == "rmse" and any(f[0] == "rmsle" for f in found):
                continue
            if name == "mse" and any(f[0] in ("rmse", "rmsle") for f in found):
                continue
            found.append((name, task, direction))
    return [{"metric": m, "task_type": t, "direction": d} for m, t, d in found]


def extract_facts(text, dm=None, target_values=None):
    """Evidence found in the text, checked against the data map. No model involved."""
    low = text.lower()
    sq = squash(text)
    facts = {"columns": [], "tables": [], "files": [], "metrics": detect_metrics(text), "target_values": [],
             "id_candidates": [], "target_candidates": [], "chars": len(text)}
    if dm is not None:
        cols, tables = set(), set()
        for t in dm.tables:
            tables.add(t.name)
            cols.update(t.column_names)
        cols.update(dm.submission_columns)
        facts["columns"] = sorted(c for c in cols if _mentioned(c, low, sq))
        facts["tables"] = sorted(t for t in tables if _mentioned(t, low, sq))
        files = {Path(t.path).name for t in dm.tables}
        if dm.submission_file:
            files.add(dm.submission_file)
        facts["files"] = sorted(f for f in files if f.lower() in low or f.lower() in sq)
        facts["id_candidates"] = [c for c in dm.submission_columns[:1] if c in facts["columns"]]
        facts["target_candidates"] = [c for c in dm.target_columns if c in facts["columns"]]
    if target_values:
        facts["target_values"] = sorted(str(v) for v in target_values if _mentioned(str(v), low, sq))
    return facts
