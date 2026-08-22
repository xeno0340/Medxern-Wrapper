import os
import io
import json
import traceback
import base64
import re
import uuid
from typing import List, Dict, Any, Optional, Tuple

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from dotenv import load_dotenv

import fitz  # PyMuPDF
from docx import Document
from PIL import Image

from openai import OpenAI

# PDF export (ReportLab)
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib import colors


# =====================================================
# Setup
# =====================================================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in .env")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="Medical Timeline Wrapper (MVP)")

UPLOAD_DIR = "uploads"
TMP_IMG_DIR = os.path.join(UPLOAD_DIR, "_tmp_pages")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TMP_IMG_DIR, exist_ok=True)

# Limits / knobs
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_PDF_RENDER_PAGES = int(os.getenv("MAX_PDF_RENDER_PAGES", "6"))
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "160"))
SCANNED_PDF_TEXT_THRESHOLD = int(os.getenv("SCANNED_PDF_TEXT_THRESHOLD", "50"))

# Models
MODEL_EXTRACT = os.getenv("OPENAI_MODEL_EXTRACT", "gpt-4o-mini")
MODEL_SUMMARY = os.getenv("OPENAI_MODEL_SUMMARY", "gpt-4o-mini")

ALLOWED_CATEGORIES = {
    "encounter", "diagnosis", "medication", "lab", "procedure", "vital", "allergy", "device"
}

ALLOWED_FLAGS = {
    "missing_date", "unreadable_text", "conflicting_info", "low_confidence", "vision_fallback", "no_text"
}


# =====================================================
# Security / Hygiene helpers
# =====================================================
_filename_strip_re = re.compile(r"[^A-Za-z0-9._-]+")

def sanitize_filename(name: str) -> str:
    """
    Avoid path traversal and weird chars. Keep extension if present.
    """
    name = (name or "upload").strip().replace("\\", "/").split("/")[-1]
    name = _filename_strip_re.sub("_", name)
    name = name.strip("._")
    return name[:180] or "upload"

def enforce_upload_limit(data: bytes) -> None:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (> {MAX_UPLOAD_MB} MB)")

def safe_save_upload(file_bytes: bytes, original_filename: str) -> Tuple[str, str, str]:
    """
    Save file under UPLOAD_DIR using UUID to avoid collisions.
    Returns (save_path, safe_name, ext)
    """
    safe_name = sanitize_filename(original_filename)
    ext = os.path.splitext(safe_name)[1].lower()
    unique = uuid.uuid4().hex
    out_name = f"{os.path.splitext(safe_name)[0]}_{unique}{ext}"
    save_path = os.path.join(UPLOAD_DIR, out_name)
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    return save_path, safe_name, ext


# =====================================================
# Helpers: extract text / render images
# =====================================================
def extract_text_from_pdf(path: str) -> str:
    doc = fitz.open(path)
    parts = []
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text and text.strip():
                parts.append(f"\n--- PAGE {i} ---\n{text}")
    finally:
        doc.close()
    return "\n".join(parts).strip()

def extract_text_from_docx(path: str) -> str:
    doc = Document(path)
    parts = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text)
    # optional: basic table capture
    for t in doc.tables:
        for row in t.rows:
            cells = [(" ".join((c.text or "").split())).strip() for c in row.cells]
            row_text = " | ".join([c for c in cells if c])
            if row_text:
                parts.append(row_text)
    return "\n".join(parts).strip()

def is_probably_scanned_pdf(extracted_text: str) -> bool:
    return len((extracted_text or "").strip()) < SCANNED_PDF_TEXT_THRESHOLD

def render_pdf_to_images(pdf_path: str, max_pages: int = MAX_PDF_RENDER_PAGES) -> List[str]:
    """
    Render first N pages to PNG files for vision fallback.
    Returns list of image file paths.
    """
    doc = fitz.open(pdf_path)
    image_paths: List[str] = []
    try:
        total = min(len(doc), max_pages)
        zoom = max(1.0, float(PDF_RENDER_DPI) / 72.0)
        mat = fitz.Matrix(zoom, zoom)
        for i in range(total):
            page = doc[i]
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_path = os.path.join(
                TMP_IMG_DIR,
                f"{os.path.basename(pdf_path)}_page_{i+1}_{uuid.uuid4().hex}.png"
            )
            pix.save(out_path)
            image_paths.append(out_path)
    finally:
        doc.close()
    return image_paths

def normalize_image_to_png_bytes(path: str) -> bytes:
    """
    Convert arbitrary image to PNG bytes (helps standardize data URLs).
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG", optimize=True)
        return out.getvalue()

def image_file_to_data_url(image_path: str) -> str:
    """
    Convert local image file to a base64 data URL for OpenAI vision.
    Always emits PNG data URL for consistency.
    """
    png_bytes = normalize_image_to_png_bytes(image_path)
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def cleanup_paths(paths: List[str]) -> None:
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


# =====================================================
# Quality helpers (patient + dedupe + flags + SOURCES)
# =====================================================
def looks_like_facility(name: str) -> bool:
    if not name:
        return False
    n = str(name).strip().lower()
    facility_keywords = [
        "hospital", "clinic", "center", "centre", "diagnostic",
        "laboratory", "lab", "medical", "care", "department",
        "institute", "pharmacy", "radiology"
    ]
    return any(k in n for k in facility_keywords)

def clean_patient_name(name: Optional[str]) -> Optional[str]:
    """
    Prevent header labels like 'MRN:' from being treated as patient name.
    Returns cleaned name or None.
    """
    if not name:
        return None

    raw = str(name).strip()
    low = raw.lower()

    bad_exact = {
        "mrn", "mrn:", "patient", "patient:", "name", "name:",
        "uhid", "uhid:", "id", "id:", "reg", "reg:", "patient name", "patient name:"
    }
    if low in bad_exact:
        return None

    # Label-like with colon: "MRN: 12345", "Name: John"
    if ":" in raw:
        left = raw.split(":", 1)[0].strip().lower()
        if left in {"mrn", "uhid", "id", "reg", "patient", "name", "patient name"}:
            return None

    # must contain letters
    if not any(c.isalpha() for c in raw):
        return None

    if len(raw) < 4:
        return None

    return raw

def sanitize_patient(patient: dict) -> dict:
    patient = patient or {"name": None, "dob": None, "sex": None}
    patient["name"] = clean_patient_name(patient.get("name"))
    if patient["name"] and looks_like_facility(patient["name"]):
        patient["name"] = None
    return patient

def normalize_text(s: str) -> str:
    return " ".join((s or "").lower().split())

def normalize_category(cat: Optional[str]) -> str:
    c = normalize_text(cat or "")
    return c if c in ALLOWED_CATEGORIES else "encounter"

def attach_source_filename(events: List[Dict[str, Any]], filename: str) -> List[Dict[str, Any]]:
    """
    Ensure each event has source_files=[filename] (or merged list).
    This is backend-deterministic and does not rely on the model.
    """
    for e in events:
        e.setdefault("source_files", [])
        if filename and filename not in e["source_files"]:
            e["source_files"].append(filename)
    return events

def dedupe_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove near-duplicates while MERGING source_files.
    Signature: (date, category, title, evidence-prefix)
    """
    index: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for e in events:
        e["category"] = normalize_category(e.get("category"))
        e.setdefault("source_files", [])

        key = (
            e.get("date") or "null",
            normalize_text(e.get("category", "")),
            normalize_text(e.get("title", "")),
            normalize_text(e.get("evidence", ""))[:160],
        )

        if key not in index:
            index[key] = e
        else:
            # merge source files into the canonical event
            canon = index[key]
            canon.setdefault("source_files", [])
            for fn in (e.get("source_files") or []):
                if fn not in canon["source_files"]:
                    canon["source_files"].append(fn)

    return list(index.values())

def dedupe_flags(flags: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for f in flags:
        key = (normalize_text(f.get("type", "")), normalize_text(f.get("message", "")))
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out

def enforce_flag_rules(events: List[Dict[str, Any]], flags: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    - Keep only allowed flag types
    - Remove duplicates
    - Remove all model missing_date flags
    - Add ONLY ONE missing_date if any undated events exist
    """
    flags = dedupe_flags(flags)
    flags = [f for f in flags if normalize_text(f.get("type", "")) in ALLOWED_FLAGS]

    undated = [e for e in events if e.get("date") is None]
    flags = [f for f in flags if normalize_text(f.get("type", "")) != "missing_date"]

    if undated:
        flags.append({"type": "missing_date", "message": f"{len(undated)} important events have no explicit date."})

    return dedupe_flags(flags)

def build_timeline(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    events = dedupe_events(events)

    def sort_key(e: Dict[str, Any]):
        d = e.get("date")
        return (d is None, d or "9999-12-31")

    # stable-ish ordering: undated last; then date asc; then title asc
    return sorted(events, key=lambda e: (e.get("date") is None, e.get("date") or "9999-12-31", normalize_text(e.get("title",""))))

def merge_patient_fields(base: dict, newp: dict) -> dict:
    """
    Fill base fields with first non-null; ignore facility names and label-only names
    """
    for k in ["name", "dob", "sex"]:
        val = (newp or {}).get(k)
        if val is None:
            continue

        if k == "name":
            cleaned = clean_patient_name(val)
            if cleaned is None:
                continue
            if looks_like_facility(cleaned):
                continue
            val = cleaned

        if base.get(k) is None:
            base[k] = val

    return base


# =====================================================
# OpenAI JSON Schemas (STRICT)
# NOTE: We do NOT require source_files from the model;
# we add it deterministically in backend after extraction.
# =====================================================
EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "patient": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"type": ["string", "null"]},
                "dob": {"type": ["string", "null"], "description": "YYYY-MM-DD if known"},
                "sex": {"type": ["string", "null"]},
            },
            "required": ["name", "dob", "sex"],
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "date": {"type": ["string", "null"], "description": "YYYY-MM-DD if known"},
                    "category": {"type": "string", "enum": sorted(list(ALLOWED_CATEGORIES))},
                    "title": {"type": "string"},
                    "details": {"type": "string"},
                    "evidence": {"type": "string"},
                    "confidence": {"type": ["number", "null"]},
                },
                "required": ["date", "category", "title", "details", "evidence", "confidence"],
            },
        },
        "flags": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "type": {"type": "string"},
                    "message": {"type": "string"},
                },
                "required": ["type", "message"],
            },
        },
    },
    "required": ["patient", "events", "flags"],
}

SUMMARY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "active_problems": {"type": "array", "items": {"type": "string"}},
        "current_medications": {"type": "array", "items": {"type": "string"}},
        "current_devices": {"type": "array", "items": {"type": "string"}},
        "key_oxygen_details": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "active_problems", "current_medications", "current_devices", "key_oxygen_details"],
}


# =====================================================
# OpenAI calls
# =====================================================
def openai_extract_from_text(raw_text: str) -> Dict[str, Any]:
    system = (
        "You are a medical document information extraction engine.\n"
        "Extract ONLY what is explicitly stated. Do NOT guess. Do NOT infer.\n"
        "Evidence must be a short exact snippet copied from the source.\n"
        "Patient name must be a human name; do not output MRN/UHID/labels or facility names.\n"
        "Focus strongly on oxygen therapy/LTOT details if present."
    )

    user = f"""
Extract structured medical timeline events from the following medical document text.

OXYGEN FOCUS:
If the document mentions oxygen therapy/LTOT/oxygen dependency, capture:
- SpO2 values + context/date
- oxygen flow rate (L/min)
- device (cylinder / concentrator / nasal cannula / mask)
- instructions (continuous / sleep / exertion / PRN)
- diagnoses relevant to hypoxemia/COPD/respiratory failure/ILD/pneumonia IF EXPLICIT

RULES:
- Extract ONLY explicit facts. No interpretation. No severity adjectives unless explicitly stated.
- Evidence must be an exact short snippet from the text.
- If an important event has no date, set date=null. Do not spam missing_date flags.
- Avoid duplicates; consolidate repeated oxygen plan lines into ONE event if clearly identical.

Event fields:
- date: YYYY-MM-DD or null
- category: one of {sorted(list(ALLOWED_CATEGORIES))}
- title: short (include key value if present e.g. "SpO2 84% RA")
- details: 1-3 lines
- evidence: exact snippet
- confidence: 0-1 if explicitly supported else null

TEXT:
{raw_text}
"""

    resp = client.responses.create(
        model=MODEL_EXTRACT,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "medical_extraction",
                "schema": EXTRACTION_SCHEMA,
                "strict": True,
            }
        },
    )
    return json.loads(resp.output_text)

def openai_extract_from_image(image_path: str) -> Dict[str, Any]:
    system = (
        "You are a medical document OCR+extraction engine.\n"
        "First read the image faithfully, then extract timeline events.\n"
        "Do NOT guess. Evidence must be exact text read from the image.\n"
        "Patient name must be a human name; do not output MRN/UHID/labels or facility names.\n"
        "Focus strongly on oxygen therapy/LTOT details if present."
    )

    data_url = image_file_to_data_url(image_path)

    user_content = [
        {"type": "input_text", "text": "Read this medical document image and extract structured medical events as JSON."},
        {"type": "input_image", "image_url": data_url},
    ]

    resp = client.responses.create(
        model=MODEL_EXTRACT,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "medical_extraction_vision",
                "schema": EXTRACTION_SCHEMA,
                "strict": True,
            }
        },
    )
    return json.loads(resp.output_text)

def openai_summarize_timeline(patient: dict, timeline: list) -> Dict[str, Any]:
    system = (
        "You are a STRICT factual medical summarizer.\n"
        "Summarize ONLY what is explicitly present in the provided events.\n"
        "FORBIDDEN: interpretation, causality language, severity adjectives, inferred age.\n"
        "Do NOT label values normal/abnormal unless evidence explicitly states so.\n"
        "Prefer oxygen/LTOT details verbatim when present."
    )

    user = f"""
Create a compact medical history summary based ONLY on the extracted events below.

RULES (strict):
- Do not infer age from DOB. Do not write age unless explicitly stated in evidence.
- No interpretation, no causal claims, no 'significant history'.
- active_problems ONLY if explicitly named as diagnoses or explicitly stated abnormal findings in evidence.
- If none are explicitly stated, active_problems must be [].

Patient: {patient}

Timeline (chronological):
{json.dumps(timeline, ensure_ascii=False, indent=2)}

Output JSON with:
- summary (8-12 lines max; factual)
- active_problems
- current_medications
- current_devices
- key_oxygen_details
"""

    resp = client.responses.create(
        model=MODEL_SUMMARY,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "medical_timeline_summary",
                "schema": SUMMARY_SCHEMA,
                "strict": True,
            }
        },
    )
    return json.loads(resp.output_text)


# =====================================================
# PDF Export Utilities (WRAPPED + SOURCE COLUMN)
# =====================================================
def _safe(s: Optional[str]) -> str:
    return (s or "").strip()

def _para(text: str, style: ParagraphStyle) -> Paragraph:
    safe = (text or "")
    safe = safe.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe = safe.replace("\n", "<br/>")
    return Paragraph(safe, style)

def build_timeline_table(events: List[Dict[str, Any]], usable_width: float) -> Table:
    styles = getSampleStyleSheet()

    cell_style = ParagraphStyle(
        "cell",
        parent=styles["BodyText"],
        fontSize=8,
        leading=10,
        alignment=TA_LEFT,
        wordWrap="CJK",
        spaceBefore=0,
        spaceAfter=0,
    )
    head_style = ParagraphStyle(
        "head",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=10,
        alignment=TA_LEFT,
        textColor=colors.white,
        spaceBefore=0,
        spaceAfter=0,
    )

    header = [
        _para("Date", head_style),
        _para("Category", head_style),
        _para("Title", head_style),
        _para("Details", head_style),
        _para("Evidence", head_style),
        _para("Source file", head_style),
    ]

    rows = [header]
    for ev in events:
        date = ev.get("date") or "Undated"
        sources = ev.get("source_files") or []
        src_text = ", ".join(sources) if sources else "—"
        rows.append([
            _para(str(date), cell_style),
            _para(str(ev.get("category", "")), cell_style),
            _para(str(ev.get("title", "")), cell_style),
            _para(str(ev.get("details", "")), cell_style),
            _para(str(ev.get("evidence", "")), cell_style),
            _para(src_text, cell_style),
        ])

    # widths rebalanced to fit the new Source column
    colWidths = [
        usable_width * 0.09,  # Date
        usable_width * 0.11,  # Category
        usable_width * 0.20,  # Title
        usable_width * 0.25,  # Details
        usable_width * 0.23,  # Evidence
        usable_width * 0.12,  # Source file
    ]

    tbl = Table(rows, colWidths=colWidths, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F2F2F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey]),
    ]))
    return tbl

def generate_timeline_pdf_bytes(
    patient: Dict[str, Any],
    timeline: List[Dict[str, Any]],
    summary_obj: Optional[Dict[str, Any]] = None,
    title: str = "Medical Timeline Report",
) -> bytes:
    patient = sanitize_patient(patient)
    timeline = build_timeline(timeline)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )

    styles = getSampleStyleSheet()
    story: List[Any] = []

    story.append(Paragraph(f"<b>{title}</b>", styles["Title"]))
    story.append(Spacer(1, 8))

    pname = _safe(patient.get("name")) or "N/A"
    pdob = _safe(patient.get("dob")) or "N/A"
    psex = _safe(patient.get("sex")) or "N/A"
    story.append(Paragraph(f"<b>Patient:</b> {pname}", styles["Normal"]))
    story.append(Paragraph(f"<b>DOB:</b> {pdob} &nbsp;&nbsp; <b>Sex:</b> {psex}", styles["Normal"]))
    story.append(Spacer(1, 10))

    if summary_obj:
        story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
        summary_text = _safe(summary_obj.get("summary"))
        if summary_text:
            for line in summary_text.splitlines():
                line = line.strip()
                if line:
                    story.append(Paragraph(line, styles["Normal"]))
        else:
            story.append(Paragraph("N/A", styles["Normal"]))
        story.append(Spacer(1, 10))

        kod = summary_obj.get("key_oxygen_details") or []
        if kod:
            story.append(Paragraph("<b>Key oxygen details</b>", styles["Heading3"]))
            for item in kod:
                story.append(Paragraph(f"• {_safe(item)}", styles["Normal"]))
            story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Timeline</b>", styles["Heading2"]))
    story.append(Spacer(1, 6))
    story.append(build_timeline_table(timeline, doc.width))

    doc.build(story)
    return buf.getvalue()


# =====================================================
# Core analysis (with backend source stamping)
# =====================================================
def _analyze_saved_file(save_path: str, filename: str, ext: str) -> Dict[str, Any]:
    """
    Analyze a saved file.
    Includes scanned PDF fallback (render pages -> vision).
    Adds source_files=[filename] to each event deterministically.
    """
    ext = (ext or "").lower()

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(save_path)
        if raw_text and not is_probably_scanned_pdf(raw_text):
            out = openai_extract_from_text(raw_text)
            out["events"] = attach_source_filename(out.get("events", []), filename)
            return out

        image_paths = render_pdf_to_images(save_path, max_pages=MAX_PDF_RENDER_PAGES)
        merged = {"patient": {"name": None, "dob": None, "sex": None}, "events": [], "flags": []}

        if not image_paths:
            merged["flags"].append(
                {"type": "no_text", "message": f"{filename}: PDF text empty and could not render pages"}
            )
            return merged

        try:
            for p in image_paths:
                page_extracted = openai_extract_from_image(p)
                merge_patient_fields(merged["patient"], page_extracted.get("patient", {}))
                merged["events"].extend(page_extracted.get("events", []))
                merged["flags"].extend(page_extracted.get("flags", []))
        finally:
            cleanup_paths(image_paths)

        merged["flags"].append(
            {"type": "vision_fallback", "message": f"{filename}: used vision fallback for scanned/low-text PDF"}
        )

        merged["events"] = attach_source_filename(merged.get("events", []), filename)
        merged["events"] = dedupe_events(merged["events"])
        merged["flags"] = dedupe_flags(merged["flags"])
        return merged

    if ext == ".docx":
        raw_text = extract_text_from_docx(save_path)
        if not raw_text.strip():
            return {
                "patient": {"name": None, "dob": None, "sex": None},
                "events": [],
                "flags": [{"type": "no_text", "message": f"{filename}: DOCX contained no readable text"}]
            }
        out = openai_extract_from_text(raw_text)
        out["events"] = attach_source_filename(out.get("events", []), filename)
        return out

    if ext in [".png", ".jpg", ".jpeg", ".webp"]:
        out = openai_extract_from_image(save_path)
        out["events"] = attach_source_filename(out.get("events", []), filename)
        return out

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported file type: {ext}. Use PDF, DOCX, PNG, JPG, JPEG, WEBP.",
    )


# =====================================================
# Routes
# =====================================================
@app.get("/")
def home():
    return {"message": "Medical Wrapper API is running. Go to /docs to test."}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        original = file.filename or "upload"
        file_bytes = await file.read()
        enforce_upload_limit(file_bytes)

        save_path, safe_name, ext = safe_save_upload(file_bytes, original)

        extracted = _analyze_saved_file(save_path, safe_name, ext)

        patient = sanitize_patient(extracted.get("patient", {"name": None, "dob": None, "sex": None}))
        timeline = build_timeline(extracted.get("events", []))
        flags = enforce_flag_rules(timeline, extracted.get("flags", []))

        return {
            "document": {"filename": safe_name, "type": ext},
            "patient": patient,
            "timeline": timeline,
            "flags": flags,
        }

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "trace": traceback.format_exc()})


@app.post("/analyze_many")
async def analyze_many(files: List[UploadFile] = File(...)):
    try:
        docs = []
        patient = {"name": None, "dob": None, "sex": None}
        all_events: List[Dict[str, Any]] = []
        all_flags: List[Dict[str, Any]] = []

        for file in files:
            original = file.filename or "upload"
            file_bytes = await file.read()
            enforce_upload_limit(file_bytes)

            save_path, safe_name, ext = safe_save_upload(file_bytes, original)

            extracted = _analyze_saved_file(save_path, safe_name, ext)

            docs.append({"filename": safe_name, "type": ext})
            merge_patient_fields(patient, extracted.get("patient", {}))
            all_events.extend(extracted.get("events", []))
            all_flags.extend(extracted.get("flags", []))

        patient = sanitize_patient(patient)
        timeline = build_timeline(all_events)
        all_flags = enforce_flag_rules(timeline, all_flags)

        return {"documents": docs, "patient": patient, "timeline": timeline, "flags": all_flags}

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "trace": traceback.format_exc()})


@app.post("/summary")
async def summary(files: List[UploadFile] = File(...)):
    """
    Upload multiple docs -> merged timeline + compact strict summary
    """
    try:
        base = await analyze_many(files)
        if isinstance(base, JSONResponse):
            return base

        patient = base["patient"]
        timeline = base["timeline"]

        summary_obj = openai_summarize_timeline(patient, timeline)

        return {**base, "summary": summary_obj}

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "trace": traceback.format_exc()})


# =====================================================
# PDF EXPORT ENDPOINTS
# =====================================================
@app.post("/export_pdf")
async def export_pdf(payload: Dict[str, Any]):
    """
    Send JSON like:
    {
      "patient": {...},
      "timeline": [...],
      "summary": {...}   // optional
    }
    Returns a PDF file (application/pdf).
    """
    try:
        patient = payload.get("patient", {"name": None, "dob": None, "sex": None})
        timeline = payload.get("timeline", [])
        summary_obj = payload.get("summary")

        pdf_bytes = generate_timeline_pdf_bytes(
            patient=patient,
            timeline=timeline,
            summary_obj=summary_obj,
            title="Medical Timeline Report",
        )

        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=medical_timeline_report.pdf"},
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "trace": traceback.format_exc()})


@app.post("/export_pdf_from_files")
async def export_pdf_from_files(files: List[UploadFile] = File(...)):
    """
    Upload docs -> auto extract + summarize -> return PDF.
    """
    try:
        base = await summary(files)
        if isinstance(base, JSONResponse):
            return base

        patient = base["patient"]
        timeline = base["timeline"]
        summary_obj = base.get("summary")

        pdf_bytes = generate_timeline_pdf_bytes(
            patient=patient,
            timeline=timeline,
            summary_obj=summary_obj,
            title="Medical Timeline Report",
        )

        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=medical_timeline_report.pdf"},
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "trace": traceback.format_exc()})
