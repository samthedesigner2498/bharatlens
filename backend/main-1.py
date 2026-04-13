"""
BharatLens Backend — v6.0

Changes from v5:
  - Tesseract removed from hot path (EasyOCR is consistently better,
    Tesseract was just slowing things down; kept only as last-resort)
  - Curved label handling: cylindrical dewarp via column-wise remapping
    detects and flattens text on round bottles/homeopathy vials
  - Richer output: OpenAI prompt now requests uses, side_effects,
    storage, and a long spoken_summary (5-6 sentences for audio)
  - spoken_summary is what gets translated + spoken — much more useful
  - simple_summary kept for on-screen display (shorter)
  - max_tokens bumped to 700 to fit richer response
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import time

import cv2
import easyocr
import httpx
import numpy as np
import pytesseract
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from gtts import gTTS
from PIL import Image, ImageEnhance, ImageFilter
import uvicorn

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("bharatlens")

app = FastAPI(title="BharatLens API", version="7.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

log.info("Loading EasyOCR (first run ~100MB download)...")
try:
    _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    log.info("EasyOCR ready")
except Exception as exc:
    _reader = None
    log.warning(f"EasyOCR failed: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# OCR SPELL CORRECTION
# ══════════════════════════════════════════════════════════════════════════════

_OCR_CORRECTIONS = [
    (r"\bparacetamoi\b",  "paracetamol"),
    (r"\bparacetamo1\b",  "paracetamol"),
    (r"\bparacetemol\b",  "paracetamol"),
    (r"\bparcetamol\b",   "paracetamol"),
    (r"\bamoxillin\b",    "amoxicillin"),
    (r"\bamoxicilin\b",   "amoxicillin"),
    (r"\bamoxycillin\b",  "amoxicillin"),
    (r"\bamoxiciliin\b",  "amoxicillin"),
    (r"\bmetfonmin\b",    "metformin"),
    (r"\bmetfonnin\b",    "metformin"),
    (r"\bcetrizine\b",    "cetirizine"),
    (r"\bcetirizlne\b",   "cetirizine"),
    (r"\bcetirizme\b",    "cetirizine"),
    (r"\bazithromycm\b",  "azithromycin"),
    (r"\bibupr0fen\b",    "ibuprofen"),
    (r"\biblprofen\b",    "ibuprofen"),
    (r"\bpantoprazol\b",  "pantoprazole"),
    (r"\bpant0prazole\b", "pantoprazole"),
    (r"\bomeprazol\b",    "omeprazole"),
    (r"\byablets?\b",     "tablets"),
    (r"\btabiet\b",       "tablet"),
    (r"\btablel\b",       "tablet"),
    (r"\bcapsuie\b",      "capsule"),
    (r"\bcapsuies\b",     "capsules"),
    (r"\bsymp\b",         "syrup"),
    (r"\b(\d+)\s*rng\b", r"\1mg"),
    (r"\b(\d+)\s*mq\b",  r"\1mg"),
]

def correct_ocr_text(text: str) -> str:
    corrected = text
    for pattern, replacement in _OCR_CORRECTIONS:
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    if corrected != text:
        log.info("OCR corrections applied")
    return corrected




# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — IMAGE PREPROCESSING + CURVED LABEL HANDLING
# ══════════════════════════════════════════════════════════════════════════════

def _resize(img: Image.Image, max_w: int = 900) -> Image.Image:
    w, h = img.size
    if w > max_w:
        scale = max_w / w
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img


def _pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))



    

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — OCR  (EasyOCR primary, Tesseract last resort only)
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _score(text: str) -> float:
    if not text or len(text) < 8:
        return 0.0
    ratio = sum(c.isalpha() for c in text) / len(text)
    return 0.0 if ratio < 0.20 else len(text) * ratio

def is_low_quality(text: str) -> bool:
    if not text:
        return True
    if len(text) < 20:
        return True
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    return alpha_ratio < 0.5

def fast_ocr(image_bytes: bytes) -> tuple[str, float]:
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=800)  # smaller = faster

    def _to_grey_arr(img: Image.Image) -> np.ndarray:
        g = img.convert("L")
        g = ImageEnhance.Contrast(g).enhance(2.0)
        g = g.filter(ImageFilter.SHARPEN)
        return np.array(g.convert("RGB"))

    arr = _to_grey_arr(base)
    text = _easyocr_variant(arr, "fast_grey")
    score = _score(text)
    return text, score


def _easyocr_variant(arr: np.ndarray, name: str) -> str:
    if _reader is None:
        return ""
    try:
        result = _reader.readtext(arr, detail=0, paragraph=True)
        text = _clean("\n".join(result))
        log.info(f"EasyOCR [{name}] {len(text)}ch | {text[:80]!r}")
        return text
    except Exception as exc:
        log.warning(f"EasyOCR [{name}] error: {exc}")
        return ""

def _tesseract_last_resort(image_bytes: bytes) -> str:
    """Only called if all EasyOCR variants return nothing."""
    log.info("Tesseract last-resort attempt")
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base)
    bw = base.convert("L")
    bw = ImageEnhance.Contrast(bw).enhance(2.5)
    arr = np.array(bw)
    t = int(np.clip(arr.mean(), 100, 180))
    pil = Image.fromarray(np.where(arr > t, 255, 0).astype(np.uint8))
    best = ""
    for psm in (6, 11, 4):
        try:
            raw = pytesseract.image_to_string(pil, config=f"--oem 3 --psm {psm}")
            t = _clean(raw)
            if _score(t) > _score(best):
                best = t
                log.info(f"Tesseract psm={psm}: {len(t)}ch | {t[:60]!r}")
        except Exception as exc:
            log.warning(f"Tesseract psm={psm} error: {exc}")
    return best




def rotation_ocr(image_bytes: bytes) -> str:
    """
    Try 90, 270, 180 degree rotations when fast OCR scores low.
    Handles labels on curved bottles photographed sideways.
    """
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=800)
    best_text, best_score = "", 0.0
    for angle in (90, 270, 180):
        rotated = base.rotate(angle, expand=True)
        g = rotated.convert("L")
        g = ImageEnhance.Contrast(g).enhance(2.0)
        g = g.filter(ImageFilter.SHARPEN)
        arr = np.array(g.convert("RGB"))
        text = _easyocr_variant(arr, f"rot_{angle}")
        s = _score(text)
        log.info(f"Rotation {angle}deg: score={s:.0f}")
        if s > best_score:
            best_score = s
            best_text = text
    return best_text

def robust_ocr(image_bytes: bytes) -> str:
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=800)

    grey = base.convert("L")
    grey = ImageEnhance.Contrast(grey).enhance(2.0)
    grey = grey.filter(ImageFilter.SHARPEN)
    arr = np.array(grey.convert("RGB"))

    try:
        boxes = _reader.readtext(arr, detail=0, paragraph=True)
        text = _clean("\n".join(boxes))

        if text:
            log.info(f"Fallback OCR: {len(text)} chars")
            return text

    except Exception as exc:
        log.warning(f"Fallback OCR error: {exc}")

    # last resort
    t = _tesseract_last_resort(image_bytes)
    if t:
        return t

    raise HTTPException(status_code=422, detail="Could not extract text.")

def run_ocr(image_bytes: bytes) -> str:
    """
    Adaptive pipeline:
    1. Fast OCR — quick single pass
    2. Rotation OCR — 90/270/180 if fast is low quality (curved/tilted labels)
    3. Robust OCR — larger image + Tesseract last resort
    Spell correction applied at the end.
    """
    fast_text, fast_score = fast_ocr(image_bytes)
    log.info(f"Fast OCR: {len(fast_text)} chars, score={fast_score:.0f}")

    if not is_low_quality(fast_text):
        log.info("Fast OCR accepted")
        log.info(f"OCR text:\n{fast_text}\n---")
        return correct_ocr_text(fast_text)

    log.info("Fast OCR low quality — trying rotation fallback")
    rot_text = rotation_ocr(image_bytes)
    rot_score = _score(rot_text)
    log.info(f"Rotation OCR: {len(rot_text)} chars, score={rot_score:.0f}")

    if not is_low_quality(rot_text) and rot_score > fast_score:
        log.info("Rotation OCR accepted")
        log.info(f"OCR text:\n{rot_text}\n---")
        return correct_ocr_text(rot_text)

    log.info("Rotation low quality — switching to robust OCR")
    result = robust_ocr(image_bytes)
    log.info(f"OCR text:\n{result}\n---")
    return correct_ocr_text(result)

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — RULE-BASED EXTRACTOR (zero-API fallback, always produces output)
# ══════════════════════════════════════════════════════════════════════════════

_FREQ_MAP = {
    r"\bOD\b":                              "once daily",
    r"\bBD\b|\bBID\b|\btwice\s+daily\b":   "twice daily",
    r"\bTDS\b|\bTID\b|\bthrice\s+daily\b": "three times daily",
    r"\bQID\b|\b4\s*times":                "four times daily",
    r"\bSOS\b":                             "only when needed",
    r"\bHS\b|\bat\s+bedtime\b|\bat\s+night\b": "at bedtime",
    r"\bbefore\s+meals?\b|\bAC\b":         "before meals",
    r"\bafter\s+meals?\b|\bPC\b":          "after meals",
}

_DOSAGE_RE  = re.compile(r"(\d+\.?\d*)\s*(mg|mcg|g\b|ml|iu|units?|tablets?|caps?|capsules?|drops?|syrup)", re.I)
_DURATION_RE = re.compile(r"(\d+)\s*(days?|weeks?|months?)", re.I)
_WARNING_KW  = ["do not use", "avoid", "caution", "warning", "not for children",
                "consult", "keep out", "allerg", "store below", "do not take"]


def rule_based_extract(ocr_text: str) -> dict:
    lines = [l.strip() for l in ocr_text.splitlines() if l.strip()]

    name = next((l for l in lines[:6] if len(l) > 3 and sum(c.isalpha() for c in l) > 2), "See label")

    dosages = _DOSAGE_RE.findall(ocr_text)
    dosage = ", ".join(f"{v}{u}" for v, u in dosages[:3]) if dosages else "See label"

    frequency = "See label"
    for pat, human in _FREQ_MAP.items():
        if re.search(pat, ocr_text, re.I):
            frequency = human
            break
    if frequency == "See label":
        m = re.search(r"(\d+)\s*times?\s*(a\s*)?(day|daily)", ocr_text, re.I)
        if m:
            frequency = f"{m.group(1)} times daily"

    dm = _DURATION_RE.search(ocr_text)
    duration = f"{dm.group(1)} {dm.group(2)}" if dm else "Not mentioned"

    warnings = next(
        (l[:120] for l in lines for kw in _WARNING_KW if kw.lower() in l.lower()),
        "Consult your doctor before use"
    )

    summary = (
        f"This medicine is {name}. "
        f"{'Dosage: ' + dosage + '. ' if dosage != 'See label' else ''}"
        f"{'Take it ' + frequency + '. ' if frequency != 'See label' else ''}"
        f"{'Duration: ' + duration + '. ' if duration != 'Not mentioned' else ''}"
        f"{warnings}. Always confirm with your doctor or pharmacist."
    )

    spoken = (
        f"This medicine is called {name}. "
        f"{'Each dose is ' + dosage + '. ' if dosage != 'See label' else 'Check the label for correct dosage. '}"
        f"{'You should take it ' + frequency + '. ' if frequency != 'See label' else ''}"
        f"{'Continue for ' + duration + '. ' if duration != 'Not mentioned' else ''}"
        f"Important: {warnings}. "
        f"If you are unsure about anything, please show this medicine to your doctor or pharmacist before taking it."
    )

    return {
        "medicine_name": name,
        "dosage": dosage,
        "frequency": frequency,
        "duration": duration,
        "warnings": warnings,
        "uses": "See label or consult pharmacist",
        "side_effects": "Consult your doctor if you feel unwell after taking this medicine",
        "storage": "Store in a cool, dry place away from sunlight",
        "simple_summary": summary,
        "spoken_summary": spoken,
        "simple_summary_telugu": summary,
        "spoken_summary_telugu": (
            f"ఈ మందు పేరు {name}. "
            + (f"ఒక్కో మోతాదు {dosage}. " if dosage != "See label" else "లేబుల్ మీద మోతాదు చూడండి. ")
            + (f"దీన్ని {frequency} తీసుకోండి. " if frequency != "See label" else "")
            + (f"మొత్తం {duration} వాడండి. " if duration != "Not mentioned" else "")
            + "ఏదైనా సందేహం ఉంటే దగ్గర్లోని మందుల షాప్ వాళ్ళని అడగండి."
        ),
        "source": "rule_based",
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — OPENAI EXTRACTION (richer, cleaner output)
# ══════════════════════════════════════════════════════════════════════════════

async def simplify_with_openai(raw_text: str) -> dict | None:
    if not OPENAI_API_KEY:
        log.warning("No OPENAI_API_KEY — using rule-based")
        return None

    prompt = f"""You are a helpful medical assistant reading a medicine label for a patient in rural India.
The text was extracted by OCR and may have minor errors — interpret it using your knowledge of Indian medicines.

YOUR STYLE — critical:
- Write like a pharmacist at a local medical shop explaining to a patient face-to-face.
- Use simple everyday words. NO medical jargon.
- Say "stomach pain" not "gastrointestinal issues", "fever" not "pyrexia", "runny nose" not "rhinitis"
- Do NOT use: "gut health", "metabolism", "inflammation", "administer", "indicated for"
- ONE practical note at the end is enough — do not repeat "consult doctor" everywhere
- Be direct and helpful, like how Tata 1mg or Netmeds explains medicines

For spoken_summary_telugu: write naturally spoken Telugu like a local pharmacist talking to a village patient.
Short sentences. Simple words. Example: "ఈ మందు డోలో. ఇది జ్వరానికి వాడతారు. రోజుకి మూడు సార్లు ఒక్కో మాత్ర తీసుకోండి."

OCR text:
{raw_text}

Return ONLY a valid JSON with ALL these exact keys:
{{
  "medicine_name": "Brand name + generic/salt name. E.g: Dolo 650 (Paracetamol 650mg)",
  "dosage": "Exact amount per dose. E.g: 1 tablet, 5ml syrup",
  "frequency": "When and how often. E.g: twice daily after meals",
  "duration": "How many days. If not on label: Not mentioned",
  "uses": "Plain language. E.g: Used for fever, headache, and body pain",
  "side_effects": "Common side effects in plain words. E.g: May cause sleepiness or mild stomach upset",
  "storage": "One sentence on how to store safely",
  "warnings": "One real practical warning. E.g: Do not take on empty stomach",
  "simple_summary": "3 short English sentences: what it is, how to take it, one key warning",
  "spoken_summary": "5-6 natural English sentences spoken directly to the patient",
  "simple_summary_telugu": "Same as simple_summary in Telugu script. Simple everyday Telugu.",
  "spoken_summary_telugu": "Same as spoken_summary in Telugu. Natural spoken Telugu like a local pharmacist."
}}

No markdown. No explanation. Return ONLY the JSON."""

    for attempt in range(1, 4):
        try:
            log.info(f"OpenAI attempt {attempt}/3")
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "max_tokens": 1000,
                    },
                    timeout=20,
                )
                if resp.status_code == 429:
                    await asyncio.sleep(5 * attempt)
                    continue
                if resp.status_code == 401:
                    log.error("OpenAI: bad API key")
                    return None
                resp.raise_for_status()
                data = resp.json()

            raw = data["choices"][0]["message"]["content"].strip()
            raw = re.sub(r"```json\s*|```\s*", "", raw).strip()
            result = json.loads(raw)
            result["source"] = "openai"

            # Validate Telugu fields contain actual Telugu characters (U+0C00-U+0C7F)
            for field in ("simple_summary_telugu", "spoken_summary_telugu"):
                val = result.get(field, "")
                if not val or not any("\u0c00" <= c <= "\u0c7f" for c in val):
                    log.warning(f"OpenAI returned non-Telugu for {field}")
                    result[field] = None

            log.info(f"OpenAI OK: {result.get('medicine_name')}")
            return result

        except json.JSONDecodeError as exc:
            log.warning(f"OpenAI attempt {attempt} JSON error: {exc}")
            await asyncio.sleep(2)
        except Exception as exc:
            log.warning(f"OpenAI attempt {attempt} error: {exc}")
            await asyncio.sleep(2)

    log.warning("OpenAI failed — using rule-based")
    return None



# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — TTS
# ══════════════════════════════════════════════════════════════════════════════

def text_to_speech(text: str, lang: str = "te") -> bytes:
    for attempt_lang in [lang, "en"]:
        try:
            tts = gTTS(text=text, lang=attempt_lang, slow=False)
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            audio = buf.read()
            log.info(f"TTS OK (lang={attempt_lang}, {len(audio)} bytes)")
            return audio
        except Exception as exc:
            log.warning(f"TTS {attempt_lang} failed: {exc}")
    return b""


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/scan-label")
async def scan_label(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    image_bytes = await image.read()

    if len(image_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Image too small.")

    log.info(f"=== Scan: {image.filename} ({len(image_bytes)//1024}KB) ===")
    t0 = time.time()

    # ✅ FIXED INDENTATION
    raw_text = run_ocr(image_bytes)

    if len(raw_text) < 50:
        log.info("Skipping OpenAI — using rule-based (short text)")
        parsed = rule_based_extract(raw_text)
    else:
        parsed = await simplify_with_openai(raw_text)
        if parsed is None:
            parsed = rule_based_extract(raw_text)

    log.info(f"Source: {parsed.get('source')} | Medicine: {parsed.get('medicine_name')}")

    # Fill missing Telugu from rule-based
    rb = rule_based_extract(raw_text)
    if not parsed.get("simple_summary_telugu"):
        parsed["simple_summary_telugu"] = rb["simple_summary_telugu"]
    if not parsed.get("spoken_summary_telugu"):
        parsed["spoken_summary_telugu"] = rb["spoken_summary_telugu"]

    # TTS uses Telugu directly from LLM — no translation API needed
    audio_text  = parsed.get("spoken_summary_telugu", "")
    audio_bytes = text_to_speech(audio_text, lang="te")

    log.info(f"=== Done {time.time()-t0:.1f}s ===")

    log.info(f"=== Done {time.time()-t0:.1f}s ===")

    return JSONResponse({
        "success":                True,
        "medicine_name":          parsed.get("medicine_name", ""),
        "dosage":                 parsed.get("dosage", ""),
        "frequency":              parsed.get("frequency", ""),
        "duration":               parsed.get("duration", ""),
        "uses":                   parsed.get("uses", ""),
        "side_effects":           parsed.get("side_effects", ""),
        "storage":                parsed.get("storage", ""),
        "warnings":               parsed.get("warnings", ""),
        "simple_summary_english": parsed.get("simple_summary", ""),
        "spoken_summary_english": parsed.get("spoken_summary", ""),
        "simple_summary_telugu":  parsed.get("simple_summary_telugu", ""),
        "spoken_summary_telugu":  parsed.get("spoken_summary_telugu", ""),
        "audio_base64":           base64.b64encode(audio_bytes).decode("utf-8"),
        "raw_ocr_text":           raw_text,
        "extraction_source":      parsed.get("source", "unknown"),
    })

@app.post("/debug-ocr")
async def debug_ocr(image: UploadFile = File(...)):
    image_bytes = await image.read()

    fast_text, score = fast_ocr(image_bytes)

    try:
        best = run_ocr(image_bytes)
    except Exception as exc:
        return JSONResponse({"error": str(exc)})

    return JSONResponse({
        "fast_ocr": fast_text,
        "score": score,
        "final": best
    })

@app.get("/health")
def health():
    return {
        "status":  "ok",
        "version": "7.0.0",
        "easyocr": "loaded" if _reader else "failed",
        "openai":  "key set" if OPENAI_API_KEY else "not set — rule-based active",
        "cost":    "~₹0.08 per scan with OpenAI",
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
