"""
BharatLens Backend — v7.0

Changes from v6 (user's version):
  - MyMemory translation REMOVED — Telugu now generated directly by OpenAI
  - OpenAI prompt generates simple_summary_telugu + spoken_summary_telugu
  - TTS uses spoken_summary_telugu directly (no translation step)
  - OCR: rotation fallback (90/270 deg) when fast OCR quality is low
  - OCR: medicine name spell-correction before sending to OpenAI
  - OpenAI prompt: pharmacy-style output (like 1mg/Netmeds), far less "consult doctor"
  - OpenAI-skip logic kept (< 50 chars → rule-based directly)
  - Adaptive fast → rotation → robust fallback chain preserved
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
pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"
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

app = FastAPI(title="BharatLens API", version="8.0.0")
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
# STAGE 1 — HELPERS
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
    if not text or len(text) < 20:
        return True
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    return alpha_ratio < 0.5


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — OCR SPELL CORRECTION
# Fix common OCR corruption of medicine names before sending to OpenAI
# ══════════════════════════════════════════════════════════════════════════════

# (ocr_pattern, correct_spelling)
# Add more as you encounter them in testing
_MED_CORRECTIONS = [
    (r"\bamoxillin\b",        "amoxicillin"),
    (r"\bparacetamol\b",      "paracetamol"),   # already correct, kept as anchor
    (r"\bparacetamoi\b",      "paracetamol"),
    (r"\bparacetamol\b",      "paracetamol"),
    (r"\bibuprofen\b",        "ibuprofen"),
    (r"\bibuprofon\b",        "ibuprofen"),
    (r"\bcetirizin\b",        "cetirizine"),
    (r"\bcetirizme\b",        "cetirizine"),
    (r"\bmetformin\b",        "metformin"),
    (r"\bmetfornin\b",        "metformin"),
    (r"\batorvastatin\b",     "atorvastatin"),
    (r"\batorvastatm\b",      "atorvastatin"),
    (r"\bciprofloxacin\b",    "ciprofloxacin"),
    (r"\bciprofloxacm\b",     "ciprofloxacin"),
    (r"\bazithromycin\b",     "azithromycin"),
    (r"\bazithromycm\b",      "azithromycin"),
    (r"\bomeprazole\b",       "omeprazole"),
    (r"\bomeprazoi\b",        "omeprazole"),
    (r"\bpantoprazole\b",     "pantoprazole"),
    (r"\bpantoprazoi\b",      "pantoprazole"),
    (r"\bramipril\b",         "ramipril"),
    (r"\benalapril\b",        "enalapril"),
    (r"\bamlodipine\b",       "amlodipine"),
    (r"\bamlodipme\b",        "amlodipine"),
    (r"\bclonamox\b",         "co-amoxiclav"),
    (r"\bdoxycycline\b",      "doxycycline"),
    (r"\bdoxycyclme\b",       "doxycycline"),
    (r"\balbendazole\b",      "albendazole"),
    (r"\bmebendazole\b",      "mebendazole"),
    (r"\bdicyclomine\b",      "dicyclomine"),
    (r"\bdicyclomme\b",       "dicyclomine"),
    (r"\bmontelukast\b",      "montelukast"),
    (r"\blevocetrizine\b",    "levocetirizine"),
    (r"\blevcetrizine\b",     "levocetirizine"),
    (r"\bsertraline\b",       "sertraline"),
    (r"\bfluoxetine\b",       "fluoxetine"),
    (r"\bmetronidazole\b",    "metronidazole"),
    (r"\bmetronidazoi\b",     "metronidazole"),
    # Common OCR character swaps
    (r"\bTabiets\b",          "Tablets"),
    (r"\bYablets\b",          "Tablets"),
    (r"\bTablets\b",          "Tablets"),   # anchor
    (r"\bCapsules\b",         "Capsules"),  # anchor
    (r"\bSymp\b",             "Syrup"),
    (r"\bSynip\b",            "Syrup"),
]


def correct_ocr_text(text: str) -> str:
    """
    Apply medicine-specific spell corrections to OCR output before
    sending to OpenAI. Fixes common character substitutions like
    m→n, i→l, o→0 that OCR engines make on medicine labels.
    """
    corrected = text
    for pattern, replacement in _MED_CORRECTIONS:
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    if corrected != text:
        log.info(f"OCR corrections applied")
    return corrected


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — OCR  (fast → rotation fallback → robust → tesseract last resort)
# ══════════════════════════════════════════════════════════════════════════════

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


def _preprocess_arr(img: Image.Image) -> np.ndarray:
    """Greyscale + contrast + sharpen → RGB array for EasyOCR."""
    g = img.convert("L")
    g = ImageEnhance.Contrast(g).enhance(2.0)
    g = g.filter(ImageFilter.SHARPEN)
    return np.array(g.convert("RGB"))


def fast_ocr(image_bytes: bytes) -> tuple[str, float]:
    """Quick single-pass OCR on resized greyscale image."""
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=800)
    arr = _preprocess_arr(base)
    text = _easyocr_variant(arr, "fast")
    return text, _score(text)


def rotation_ocr(image_bytes: bytes) -> str:
    """
    Try rotating the image 90° and 270° when fast OCR quality is low.
    Helps with curved bottle labels photographed from an angle,
    and labels that are physically sideways on the packaging.
    Returns the highest-scoring rotation result.
    """
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=800)

    candidates = []
    for angle in (90, 270, 180):
        rotated = base.rotate(angle, expand=True)
        arr = _preprocess_arr(rotated)
        text = _easyocr_variant(arr, f"rot{angle}")
        s = _score(text)
        if s > 0:
            candidates.append((text, s, angle))
            log.info(f"Rotation {angle}°: score={s:.0f}")

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[1], reverse=True)
    best_text, best_score, best_angle = candidates[0]
    log.info(f"Best rotation: {best_angle}° (score={best_score:.0f})")
    return best_text


def robust_ocr(image_bytes: bytes) -> str:
    """Full-resolution OCR as final EasyOCR attempt."""
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=900)
    arr = _preprocess_arr(base)
    try:
        boxes = _reader.readtext(arr, detail=0, paragraph=True)
        text = _clean("\n".join(boxes))
        if text:
            log.info(f"Robust OCR: {len(text)} chars")
            return text
    except Exception as exc:
        log.warning(f"Robust OCR error: {exc}")
    return ""


def _tesseract_last_resort(image_bytes: bytes) -> str:
    """Only called if every EasyOCR attempt returns nothing."""
    log.info("Tesseract last-resort")
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    base = _resize(base, max_w=900)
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
        except Exception as exc:
            log.warning(f"Tesseract psm={psm} error: {exc}")
    return best


def run_ocr(image_bytes: bytes) -> str:
    """
    Adaptive OCR pipeline:
      1. Fast OCR (small image, single pass) — accepts if quality is good
      2. Rotation fallback (90/270/180°) — for curved/tilted labels
      3. Robust OCR (full resolution) — slower but thorough
      4. Tesseract last resort — only if EasyOCR completely fails
    """
    # Step 1: fast pass
    fast_text, fast_score = fast_ocr(image_bytes)
    log.info(f"Fast OCR: {len(fast_text)} chars, score={fast_score:.0f}")

    if not is_low_quality(fast_text):
        log.info("Fast OCR accepted")
        log.info(f"OCR text:\n{fast_text}\n---")
        return fast_text

    # Step 2: rotation fallback
    log.info("Fast OCR low quality — trying rotation fallback")
    rot_text = rotation_ocr(image_bytes)
    if rot_text and not is_low_quality(rot_text):
        log.info("Rotation OCR accepted")
        log.info(f"OCR text:\n{rot_text}\n---")
        return rot_text

    # Step 3: robust full-res
    log.info("Rotation OCR low quality — trying robust OCR")
    rob_text = robust_ocr(image_bytes)

    # Pick best between rotation and robust
    if _score(rob_text) >= _score(rot_text) and rob_text:
        best = rob_text
    elif rot_text:
        best = rot_text
    else:
        best = rob_text

    if best:
        log.info(f"Robust/rotation OCR accepted ({len(best)} chars)")
        log.info(f"OCR text:\n{best}\n---")
        return best

    # Step 4: tesseract last resort
    t = _tesseract_last_resort(image_bytes)
    if t:
        log.info("Tesseract last resort used")
        return t

    raise HTTPException(
        status_code=422,
        detail=(
            "Could not extract text from this image. "
            "Try better lighting, hold phone 15–20cm from label, "
            "keep text in focus. For round bottles, photograph the flat side of the label."
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — RULE-BASED EXTRACTOR (zero-API fallback, always produces output)
# ══════════════════════════════════════════════════════════════════════════════

_FREQ_MAP = {
    r"\bOD\b":                                  "once daily",
    r"\bBD\b|\bBID\b|\btwice\s+daily\b":        "twice daily",
    r"\bTDS\b|\bTID\b|\bthrice\s+daily\b":      "three times daily",
    r"\bQID\b|\b4\s*times":                     "four times daily",
    r"\bSOS\b":                                 "only when needed",
    r"\bHS\b|\bat\s+bedtime\b|\bat\s+night\b":  "at bedtime",
    r"\bbefore\s+meals?\b|\bAC\b":              "before meals",
    r"\bafter\s+meals?\b|\bPC\b":               "after meals",
}
_DOSAGE_RE   = re.compile(r"(\d+\.?\d*)\s*(mg|mcg|g\b|ml|iu|units?|tablets?|caps?|capsules?|drops?|syrup)", re.I)
_DURATION_RE = re.compile(r"(\d+)\s*(days?|weeks?|months?)", re.I)
_WARNING_KW  = ["do not use", "avoid", "caution", "warning", "not for children",
                "consult", "keep out", "allerg", "store below", "do not take"]


def rule_based_extract(ocr_text: str) -> dict:
    lines = [l.strip() for l in ocr_text.splitlines() if l.strip()]
    name  = next((l for l in lines[:6] if len(l) > 3 and sum(c.isalpha() for c in l) > 2), "See label")

    dosages = _DOSAGE_RE.findall(ocr_text)
    dosage  = ", ".join(f"{v}{u}" for v, u in dosages[:3]) if dosages else "See label"

    frequency = "See label"
    for pat, human in _FREQ_MAP.items():
        if re.search(pat, ocr_text, re.I):
            frequency = human
            break
    if frequency == "See label":
        m = re.search(r"(\d+)\s*times?\s*(a\s*)?(day|daily)", ocr_text, re.I)
        if m:
            frequency = f"{m.group(1)} times daily"

    dm       = _DURATION_RE.search(ocr_text)
    duration = f"{dm.group(1)} {dm.group(2)}" if dm else "Not mentioned"
    warnings = next(
        (l[:120] for l in lines for kw in _WARNING_KW if kw.lower() in l.lower()),
        "Keep out of reach of children"
    )

    summary = (
        f"This medicine is {name}. "
        f"{'Take ' + dosage + '. ' if dosage != 'See label' else ''}"
        f"{'Take it ' + frequency + '. ' if frequency != 'See label' else ''}"
        f"{'Continue for ' + duration + '. ' if duration != 'Not mentioned' else ''}"
        f"{warnings}."
    )
    spoken_telugu = (
        f"ఈ మందు పేరు {name}. "
        f"{'మోతాదు ' + dosage + '. ' if dosage != 'See label' else 'మోతాదు కోసం లేబుల్ చూడండి. '}"
        f"{'రోజుకు ' + frequency + ' తీసుకోండి. ' if frequency != 'See label' else ''}"
        f"{'మొత్తం ' + duration + ' తీసుకోండి. ' if duration != 'Not mentioned' else ''}"
        f"జాగ్రత్త: {warnings}."
    )
    spoken_hindi = (
        f"इस दवा का नाम {name} है. "
        f"{'एक बार में ' + dosage + ' लें. ' if dosage != 'See label' else 'खुराक के लिए लेबल देखें. '}"
        f"{'इसे ' + frequency + ' लें. ' if frequency != 'See label' else ''}"
        f"{'कुल ' + duration + ' तक लें. ' if duration != 'Not mentioned' else ''}"
        f"सावधानी: {warnings}."
    )

    return {
        "medicine_name":         name,
        "dosage":                dosage,
        "frequency":             frequency,
        "duration":              duration,
        "warnings":              warnings,
        "uses":                  "లేబుల్ చూడండి",
        "side_effects":          "ఏదైనా సమస్య వస్తే వైద్యుడిని సంప్రదించండి",
        "storage":               "చల్లని, పొడి చోట భద్రపరచండి",
        "simple_summary":        summary,
        "simple_summary_telugu": summary,
        "spoken_summary":        spoken_telugu,
        "spoken_summary_telugu": spoken_telugu,
        "spoken_summary_hindi":  spoken_hindi,
        "source":                "rule_based",
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — OPENAI EXTRACTION
# Generates both English and Telugu directly — no translation step needed
# ══════════════════════════════════════════════════════════════════════════════

async def simplify_with_openai(raw_text: str) -> dict | None:
    if not OPENAI_API_KEY:
        log.warning("No OPENAI_API_KEY — using rule-based")
        return None

    prompt = f"""You are a medical information assistant helping patients in rural Telangana, India.
The text below was read by OCR from a medicine label and may have minor errors.
Interpret it carefully.

YOUR JOB: Provide pharmacy-style information (like Tata 1mg or Netmeds) — clear, structured, practical.
Write like a friendly pharmacist explaining to a patient, not a doctor writing clinical notes.

STRICT RULES:
1. Avoid abstract medical terms. Use plain words:
   - NOT "gut health" → SAY "stomach problems or digestion"
   - NOT "inflammation" → SAY "swelling or pain"
   - NOT "antipyretic" → SAY "reduces fever"
   - NOT "analgesic" → SAY "relieves pain"
   - NOT "prophylaxis" → SAY "to prevent infection"
2. Do NOT use "consult your doctor" more than once across the entire response.
3. Do NOT use words like "unfortunately", "however", "it is important to note".
4. For uses: list 2-3 specific symptoms this medicine treats. Be direct.
   Example: "used for fever, body pain, and headache"
   Example: "used for stomach pain, gas, bloating, and indigestion"
5. For side_effects: name 2-3 real common side effects, not vague warnings.
   Example: "may cause nausea, drowsiness, or loose stools in some people"
6. For storage: one practical sentence. Example: "Keep in a cool dry place, away from sunlight and children."
7. spoken_summary_telugu: Write 5-6 sentences DIRECTLY IN TELUGU SCRIPT.
   Speak like a pharmacist to the patient. Include medicine name, what it is for,
   how much to take, how many times a day, for how long, and one key warning.
   Use simple everyday Telugu that a village person can understand.
   Do NOT transliterate — write in actual Telugu script (తెలుగు లిపి).
8. simple_summary_telugu: Write 2-3 sentences DIRECTLY IN TELUGU SCRIPT.
   Short version of the spoken summary for display on screen.
9. spoken_summary_hindi: Write 5-6 sentences DIRECTLY IN HINDI SCRIPT (Devanagari).
   Same content as spoken_summary_telugu but in Hindi.
   Simple everyday Hindi that a village person anywhere in India can understand.
   Do NOT transliterate — write in actual Hindi script (हिंदी).

Return ONLY a valid JSON object with these exact keys:

{{
  "medicine_name": "Brand name + generic/salt name. Correct any obvious OCR errors.",
  "dosage": "How much per dose. E.g: 1 tablet (500mg), 5ml syrup. If missing: Not mentioned on label",
  "frequency": "How many times per day and when. E.g: twice daily after meals. If missing: Not mentioned",
  "duration": "How many days. If missing: Not mentioned on label",
  "uses": "2-3 specific symptoms or conditions this medicine treats. Plain words only.",
  "side_effects": "2-3 real common side effects in plain words.",
  "storage": "One practical storage instruction.",
  "warnings": "Single most important warning for this specific medicine. No generic disclaimers.",
  "simple_summary": "2-3 sentences in plain English for display: what it is, how to take it, key warning.",
  "simple_summary_telugu": "2-3 sentences in Telugu script for display on screen.",
  "spoken_summary": "5-6 plain English sentences for audio: name, treats, dosage, frequency, duration, warning.",
  "spoken_summary_telugu": "5-6 sentences in Telugu script for audio playback. Natural spoken Telugu.",
  "spoken_summary_hindi": "5-6 sentences in Hindi script for audio playback. Natural spoken Hindi."
}}

OCR text:
{raw_text}

Return ONLY the JSON. No markdown. No code fences. No explanation before or after."""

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
                        "max_tokens": 1200,
                    },
                    timeout=25,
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
# STAGE 6 — TTS  (uses Telugu text directly, no translation needed)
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

    # OCR
    raw_text = run_ocr(image_bytes)

    # Spell-correct common OCR medicine name errors before LLM
    corrected_text = correct_ocr_text(raw_text)

    # Extract — skip OpenAI if text too short
    if len(corrected_text.strip()) < 50:
        log.info("Short OCR text — using rule-based directly")
        parsed = rule_based_extract(corrected_text)
    else:
        parsed = await simplify_with_openai(corrected_text)
        if parsed is None:
            parsed = rule_based_extract(corrected_text)

    log.info(f"Source: {parsed.get('source')} | Medicine: {parsed.get('medicine_name')}")

    # Generate both Telugu and Hindi audio in parallel
    spoken_telugu = parsed.get("spoken_summary_telugu") or parsed.get("spoken_summary", "")
    spoken_hindi  = parsed.get("spoken_summary_hindi", "")

    # Run both TTS calls concurrently — saves ~1-2s vs sequential
    async def _tts(text, lang):
        if not text:
            return b""
        return await asyncio.to_thread(text_to_speech, text, lang)

    audio_te, audio_hi = await asyncio.gather(
        _tts(spoken_telugu, "te"),
        _tts(spoken_hindi,  "hi"),
    )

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
        "spoken_summary_hindi":   parsed.get("spoken_summary_hindi", ""),
        "audio_telugu_base64":    base64.b64encode(audio_te).decode("utf-8"),
        "audio_hindi_base64":     base64.b64encode(audio_hi).decode("utf-8"),
        "raw_ocr_text":           raw_text,
        "corrected_ocr_text":     corrected_text,
        "extraction_source":      parsed.get("source", "unknown"),
    })


@app.post("/debug-ocr")
async def debug_ocr(image: UploadFile = File(...)):
    """
    Diagnose OCR quality per rotation variant.
    curl -X POST http://localhost:8000/debug-ocr -F "image=@photo.jpg"
    """
    image_bytes = await image.read()
    fast_text, fast_score = fast_ocr(image_bytes)
    rot_text = rotation_ocr(image_bytes)

    try:
        final = run_ocr(image_bytes)
        corrected = correct_ocr_text(final)
    except Exception as exc:
        return JSONResponse({"error": str(exc)})

    return JSONResponse({
        "fast_ocr":      fast_text,
        "fast_score":    fast_score,
        "fast_quality":  "ok" if not is_low_quality(fast_text) else "low",
        "rotation_ocr":  rot_text,
        "rotation_score": _score(rot_text),
        "final_ocr":     final,
        "corrected_ocr": corrected,
        "rule_based":    rule_based_extract(corrected),
    })


@app.get("/health")
def health():
    return {
        "status":    "ok",
        "version":   "8.0.0",
        "easyocr":   "loaded" if _reader else "failed",
        "openai":    "key set" if OPENAI_API_KEY else "not set — rule-based active",
        "languages":  "Telugu + Hindi audio generated by OpenAI directly",
        "cost":      "~₹0.08 per scan with OpenAI",
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
