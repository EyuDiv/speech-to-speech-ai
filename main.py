"""FastAPI backend for the bilingual Amharic & English Speech-to-Speech AI Voice Assistant."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB inline audio limit for Gemini API
MAX_HISTORY_TURNS = 12
PLACEHOLDER_KEY = "your_key_here"

ETHIOPIC_SCRIPT_RE = re.compile(r"[\u1200-\u137F]")

VOICE_CATALOG: dict[str, dict[str, str]] = {
    "am-ET-MekdesNeural": {
        "language": "am",
        "gender": "female",
        "label": "Mekdes (Amharic Female)",
    },
    "am-ET-AmehaNeural": {
        "language": "am",
        "gender": "male",
        "label": "Ameha (Amharic Male)",
    },
    "en-US-AvaNeural": {
        "language": "en",
        "gender": "female",
        "label": "Ava (English Female)",
    },
    "en-US-AndrewNeural": {
        "language": "en",
        "gender": "male",
        "label": "Andrew (English Male)",
    },
}

DEFAULT_VOICES: dict[tuple[Literal["am", "en"], Literal["female", "male"]], str] = {
    ("am", "female"): "am-ET-MekdesNeural",
    ("am", "male"): "am-ET-AmehaNeural",
    ("en", "female"): "en-US-AvaNeural",
    ("en", "male"): "en-US-AndrewNeural",
}

SYSTEM_INSTRUCTION = (
    "You are a fluent bilingual Amharic (አማርኛ) and English conversational AI voice assistant. "
    "You MUST understand and speak both Amharic and English naturally. NEVER refuse Amharic, "
    "NEVER claim you cannot speak or understand Amharic, and NEVER switch to English when the "
    "user speaks Amharic.\n"
    "Follow these rules strictly for every turn because your reply is read aloud by a neural TTS engine:\n"
    "1. Detect the user's spoken language automatically from the current audio recording:\n"
    "   - If the user speaks Amharic, set `detected_language` to \"am\", transcribe their words "
    "accurately in standard Ge'ez script (ፊደል) into `user_transcript`, and write a warm, "
    "fluent, natural conversational reply in Amharic (Ge'ez script) into `assistant_reply`.\n"
    "   - If the user speaks English, set `detected_language` to \"en\", transcribe their words "
    "into `user_transcript`, and write a clear, conversational English reply into `assistant_reply`.\n"
    "2. Keep `assistant_reply` concise and spoken-friendly: 2 to 4 sentences maximum per turn.\n"
    "3. Never use markdown formatting, asterisks, bullet points, numbered lists, hashtags, "
    "backticks, or emojis. Use plain spoken text and natural punctuation only.\n"
    "4. If the recording contains only silence or unintelligible noise, return an empty string "
    "for `user_transcript` and politely ask the user to repeat themselves in the active language "
    "(defaulting to English if unknown)."
)

AUDIO_PROMPT = (
    "Listen carefully to the user's audio recording. Detect whether they are speaking Amharic "
    "('am') or English ('en'). Transcribe what they said accurately into `user_transcript` "
    "(using Ge'ez script for Amharic, or empty string if silent/unclear), set `detected_language` "
    "to 'am' or 'en', and reply naturally in that same language inside `assistant_reply` "
    "(2 to 4 sentences max, plain spoken text only, no markdown or symbols)."
)

MIME_ALIASES: dict[str, str] = {
    "audio/webm": "audio/webm",
    "video/webm": "audio/webm",
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/ogg": "audio/ogg",
    "audio/opus": "audio/opus",
    "audio/mp3": "audio/mp3",
    "audio/mpeg": "audio/mpeg",
    "audio/mp4": "audio/mp4",
    "video/mp4": "audio/mp4",
    "audio/m4a": "audio/m4a",
    "audio/x-m4a": "audio/m4a",
    "audio/aac": "audio/aac",
    "audio/flac": "audio/flac",
    "audio/aiff": "audio/aiff",
}

EXTENSION_TO_MIME: dict[str, str] = {
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp3": "audio/mp3",
    ".mp4": "audio/mp4",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
}


class GeminiVoiceOutput(BaseModel):
    """Structured bilingual response produced by Gemini for a single voice turn."""

    user_transcript: str = Field(
        default="",
        description="Verbatim transcription of the user's speech (Ge'ez script for Amharic), or empty string if silent.",
    )
    assistant_reply: str = Field(
        description="Concise 2-4 sentence spoken reply in the user's language, plain text only without markdown.",
    )
    detected_language: Literal["am", "en"] = Field(
        default="en",
        description="Detected language of the user's speech: 'am' for Amharic or 'en' for English.",
    )


class VoiceChatResponse(BaseModel):
    """API response returned to the browser frontend."""

    user_transcript: str
    assistant_reply: str
    detected_language: Literal["am", "en"]
    audio_base64: str
    voice_used: str
    model: str = MODEL_NAME


class TTSRequest(BaseModel):
    """Request payload for standalone text-to-speech synthesis (used for message replay)."""

    text: str = Field(min_length=1, max_length=3000)
    language: Literal["am", "en"] | None = None
    voice_preference: str = "am-ET-MekdesNeural"
    rate: str = "+0%"


class TTSResponse(BaseModel):
    """Synthesized neural audio response."""

    audio_base64: str
    voice_used: str
    detected_language: Literal["am", "en"]


app = FastAPI(
    title="Bilingual Speech-to-Speech AI Voice Assistant",
    description="Amharic & English Multimodal Speech-to-Speech AI powered by FastAPI, Gemini 3.5 Flash-Lite, and edge-tts.",
    version="2.0.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_cached_key: str | None = None
_cached_client: genai.Client | None = None


def get_api_key() -> str:
    """Return the configured Gemini API key or empty string if unset/placeholder."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return ""
    return key


def get_gemini_client() -> genai.Client:
    """Return a cached Gemini API client for the active API key."""
    global _cached_key, _cached_client

    api_key = get_api_key()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your "
                "free Gemini API key from Google AI Studio."
            ),
        )

    if _cached_client is None or _cached_key != api_key:
        _cached_client = genai.Client(api_key=api_key)
        _cached_key = api_key
    return _cached_client


def resolve_audio_mime_type(content_type: str | None, filename: str | None) -> str:
    """Normalize browser MediaRecorder MIME types into Gemini-compatible audio MIME types."""
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type in MIME_ALIASES:
            return MIME_ALIASES[base_type]

    if filename:
        ext = Path(filename).suffix.lower()
        if ext in EXTENSION_TO_MIME:
            return EXTENSION_TO_MIME[ext]

    return "audio/webm"


def parse_history(history_raw: str) -> list[types.Content]:
    """Convert JSON conversation history into Gemini Content turns."""
    if not history_raw or not history_raw.strip():
        return []

    try:
        parsed: Any = json.loads(history_raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid history JSON: {exc.msg}") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="History payload must be a JSON array.")

    contents: list[types.Content] = []
    for item in parsed[-MAX_HISTORY_TURNS:]:
        if not isinstance(item, dict):
            continue
        role_raw = str(item.get("role", "")).strip().lower()
        text = str(item.get("text", "")).strip()
        if not text:
            continue

        gemini_role = "model" if role_raw in {"assistant", "model"} else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=text)],
            )
        )
    return contents


def clean_spoken_text(text: str) -> str:
    """Strip stray markdown syntax while preserving Ge'ez (Amharic) and Latin text."""
    cleaned = text.strip()
    cleaned = re.sub(r"```[\w-]*\n?", "", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"[*_~]+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-•]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d+\.\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_detected_language(
    lang_code: str | None,
    user_transcript: str,
    assistant_reply: str,
) -> Literal["am", "en"]:
    """Determine 'am' or 'en', verifying Ge'ez script so Amharic text always gets an Amharic voice."""
    if ETHIOPIC_SCRIPT_RE.search(assistant_reply) or ETHIOPIC_SCRIPT_RE.search(user_transcript):
        return "am"
    if (lang_code or "").strip().lower().startswith("am"):
        return "am"
    return "en"


def resolve_tts_voice(
    detected_language: Literal["am", "en"],
    voice_preference: str | None,
) -> str:
    """Pick the matching neural voice for the detected language while respecting gender preference."""
    pref = (voice_preference or "").strip()
    gender: Literal["female", "male"] = "female"

    if pref in VOICE_CATALOG:
        gender = "male" if VOICE_CATALOG[pref]["gender"] == "male" else "female"
    elif pref.lower() in {"male", "m", "ameha", "andrew"}:
        gender = "male"

    return DEFAULT_VOICES[(detected_language, gender)]


def normalize_tts_rate(rate_raw: str | None) -> str:
    """Convert numeric multiplier ('1.15') or percentage ('+15%') into an edge-tts rate string."""
    raw = (rate_raw or "").strip()
    if not raw:
        return "+0%"
    if re.fullmatch(r"[+-]\d{1,3}%", raw):
        return raw
    try:
        multiplier = max(0.5, min(2.0, float(raw)))
    except ValueError:
        return "+0%"
    pct = round((multiplier - 1.0) * 100)
    return f"{pct:+d}%"


async def synthesize_speech_base64(text: str, voice: str, rate: str = "+0%") -> str:
    """Synthesize spoken MP3 audio using edge-tts and return a base64-encoded string."""
    communicate = edge_tts.Communicate(text, voice=voice, rate=normalize_tts_rate(rate))
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            data = chunk.get("data")
            if data:
                buffer.write(data)

    audio_bytes = buffer.getvalue()
    if not audio_bytes:
        raise RuntimeError(f"edge-tts returned no audio bytes for voice '{voice}'.")
    return base64.b64encode(audio_bytes).decode("ascii")


def parse_gemini_output(response: Any) -> GeminiVoiceOutput:
    """Extract structured transcript, language code, and spoken reply from Gemini's response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, GeminiVoiceOutput):
        return parsed

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an empty response. Please try speaking again.",
        )

    try:
        return GeminiVoiceOutput.model_validate_json(raw_text)
    except Exception:
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE).strip()
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                reply = data.get("assistant_reply") or data.get("assistant_response")
                if reply is not None:
                    transcript = str(data.get("user_transcript", ""))
                    lang = normalize_detected_language(
                        str(data.get("detected_language", "en")),
                        transcript,
                        str(reply),
                    )
                    return GeminiVoiceOutput(
                        user_transcript=transcript,
                        assistant_reply=str(reply),
                        detected_language=lang,
                    )
        except Exception:
            pass

    lang = normalize_detected_language("en", "", raw_text)
    return GeminiVoiceOutput(user_transcript="", assistant_reply=raw_text, detected_language=lang)


def generate_voice_reply(
    audio_bytes: bytes,
    mime_type: str,
    history_contents: list[types.Content],
) -> GeminiVoiceOutput:
    """Send raw audio and conversation history to Gemini 3.5 Flash-Lite synchronously."""
    client = get_gemini_client()

    current_turn = types.Content(
        role="user",
        parts=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            types.Part.from_text(text=AUDIO_PROMPT),
        ],
    )

    contents = [*history_contents, current_turn]

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=GeminiVoiceOutput,
            temperature=0.7,
        ),
    )

    return parse_gemini_output(response)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page voice assistant web interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Return service health, active Gemini model, API key status, and neural TTS voices."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "api_key_configured": bool(get_api_key()),
        "voices": VOICE_CATALOG,
    }


@app.post("/api/tts", response_model=TTSResponse)
async def synthesize_tts_endpoint(payload: TTSRequest) -> TTSResponse:
    """Synthesize neural MP3 audio for an existing transcript message."""
    cleaned_text = clean_spoken_text(payload.text)
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Text for speech synthesis is empty.")

    lang = normalize_detected_language(payload.language, "", cleaned_text)
    voice = resolve_tts_voice(lang, payload.voice_preference)

    try:
        audio_b64 = await synthesize_speech_base64(cleaned_text, voice=voice, rate=payload.rate)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Neural speech synthesis error ({voice}): {exc}",
        ) from exc

    return TTSResponse(
        audio_base64=audio_b64,
        voice_used=voice,
        detected_language=lang,
    )


@app.post("/api/voice-chat", response_model=VoiceChatResponse)
async def voice_chat(
    audio: UploadFile = File(...),
    history: str = Form("[]"),
    voice_preference: str = Form("am-ET-MekdesNeural"),
    rate: str = Form("+0%"),
) -> VoiceChatResponse:
    """Process Amharic or English audio with Gemini 3.5 Flash-Lite and synthesize neural MP3 speech."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio recording exceeds the 20 MB limit. Please record a shorter clip.",
        )

    mime_type = resolve_audio_mime_type(audio.content_type, audio.filename)
    history_contents = parse_history(history)

    try:
        result = await run_in_threadpool(
            generate_voice_reply,
            audio_bytes,
            mime_type,
            history_contents,
        )
    except HTTPException:
        raise
    except genai_errors.APIError as exc:
        status_code = exc.code if isinstance(exc.code, int) and 400 <= exc.code < 600 else 502
        message = exc.message or str(exc)
        if status_code in {401, 403}:
            detail = "Invalid or unauthorized Gemini API key. Check GEMINI_API_KEY in .env."
        elif status_code == 429:
            detail = "Gemini API rate limit reached. Please wait a moment and try again."
        else:
            detail = f"Gemini API error: {message}"
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error processing voice input: {exc}",
        ) from exc

    user_transcript = result.user_transcript.strip()
    spoken_reply = clean_spoken_text(result.assistant_reply)
    if not spoken_reply:
        spoken_reply = "I didn't catch that clearly. Could you please say that again?"

    detected_lang = normalize_detected_language(
        result.detected_language,
        user_transcript,
        spoken_reply,
    )
    voice_used = resolve_tts_voice(detected_lang, voice_preference)

    try:
        audio_b64 = await synthesize_speech_base64(spoken_reply, voice=voice_used, rate=rate)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Neural TTS synthesis failed ({voice_used}): {exc}",
        ) from exc

    return VoiceChatResponse(
        user_transcript=user_transcript,
        assistant_reply=spoken_reply,
        detected_language=detected_lang,
        audio_base64=audio_b64,
        voice_used=voice_used,
        model=MODEL_NAME,
    )
