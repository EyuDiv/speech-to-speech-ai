# Speech-to-Speech AI Voice Assistant

A lightweight, single-port **bilingual Amharic (አማርኛ) & English Speech-to-Speech AI Voice Assistant** built with **FastAPI**, the **Google Gen AI SDK (`google-genai`)**, **`gemini-3.5-flash-lite`**, **`edge-tts`** neural voices, and browser Web Audio (`MediaRecorder` + HTML5 `<audio>`). Designed for a **"Fundamentals of AI"** university assignment and live presentation demo.

---

## Group Members

| No. | Name | ID |
| :-: | :--- | :---: |
| 1 | Andebet Tesfa | 160158 |
| 2 | Eyual Yimer | 160536 |
| 3 | Genet Zewdu | 160588 |
| 4 | Kibret Belay | 160773 |
| 5 | Mahilet Mengstu | 160812 |
| 6 | Meaza Tesfaye | 160839 |
| 7 | Melat Gugsa | 160884 |
| 8 | Mihiret Asregid | 160935 |
| 9 | Tirualem Cheire | 161236 |
| 10 | Woynshet Abebaw | 161279 |
| 11 | Yimen Anmaw | 161329 |
| 12 | Zelekew Belay | 161374 |

---

## AI System Architecture

Traditional voice assistants use a **3-stage cascaded pipeline**:

```text
Audio -> [Stage 1: Separate ASR Model] -> Text -> [Stage 2: Text-Only LLM] -> Text -> [Stage 3: TTS Engine]
```

This application replaces the separate Speech-to-Text (ASR) model with **Native Multimodal Audio Understanding** powered by **`gemini-3.5-flash-lite`**:

```mermaid
flowchart LR
    A["1. Audio Input<br/>Browser Microphone + MediaRecorder<br/>(WebM / OGG / MP4)"] --> B["2. FastAPI Backend<br/>POST /api/voice-chat<br/>Multipart Audio + Chat History"]
    B --> C["3. Multimodal LLM Understanding<br/>Gemini 3.5 Flash-Lite (google-genai SDK)<br/>Direct Audio + System Instruction"]
    C --> D["4. Structured JSON Output<br/>user_transcript + detected_language<br/>+ plain-text assistant_reply"]
    D --> E["5. Neural TTS Synthesis<br/>edge-tts (am-ET-MekdesNeural / Ameha<br/>or en-US-AvaNeural / Andrew) -> Base64 MP3"]
    E --> F["6. HTML5 Audio Output<br/>Browser &lt;audio&gt; Player<br/>+ Persistent Transcript UI"]
```

### How Each Stage Works

#### 1. Audio Input (Browser Frontend — `static/index.html`)
- **Capture:** Uses `navigator.mediaDevices.getUserMedia({ audio: true })` and the browser's `MediaRecorder` API to record spoken audio in real time (selecting `audio/webm;codecs=opus`, `audio/ogg;codecs=opus`, or `audio/mp4` based on browser support).
- **Real-Time Visualization:** Connects the live `MediaStream` to a Web Audio API `AnalyserNode` (`AudioContext`) to render an active frequency waveform on an HTML5 `<canvas>` alongside a pulsing microphone button.
- **Interaction Modes:** Supports both **Hold to Talk** (pointer press/release or Spacebar) and **Toggle Mic** (click to start, click to stop & send).

#### 2. Multimodal LLM Understanding (Backend — `main.py`)
- **Direct Audio Ingestion:** FastAPI receives the audio blob and conversation history at `POST /api/voice-chat`, normalizes the MIME type, and passes raw audio bytes directly to **`gemini-3.5-flash-lite`** using `types.Part.from_bytes(...)` in the `google-genai` SDK.
- **System Instruction for Bilingual Spoken Output:** Gemini automatically detects whether the user is speaking **Amharic (`"am"`)** or **English (`"en"`)** and replies fluently in that same language (Ge'ez script for Amharic) in **2–4 sentences** with **no markdown, asterisks, or bullet points**.
- **Structured JSON Output:** Using `response_mime_type="application/json"` and a Pydantic `response_schema` (`GeminiVoiceOutput`), a **single** Gemini API call produces:
  - `user_transcript`: What the user said (displayed in the live chat transcript and appended to multi-turn context).
  - `assistant_reply`: The spoken reply (also sanitized server-side via `clean_spoken_text()` as a safeguard).
  - `detected_language`: `"am"` or `"en"` (verified against Ethiopic script range `\u1200-\u137F`).
- **Neural Speech Synthesis (`edge-tts`):** FastAPI synthesizes natural MP3 audio using Microsoft neural voices (`am-ET-MekdesNeural` / `am-ET-AmehaNeural` for Amharic; `en-US-AvaNeural` / `en-US-AndrewNeural` for English) and returns `audio_base64` inside the response.
- **Multi-Turn Memory:** Recent conversation turns (`history`) are sent as `types.Content(role="user" | "model", ...)` entries so the assistant remembers context across follow-up questions.

#### 3. Speech Synthesis Playback & Persistence (`static/index.html`)
- **HTML5 `<audio>` Playback:** Upon receiving `audio_base64`, the browser decodes the MP3 blob into an object URL and plays it automatically via `<audio id="ttsAudioPlayer">`.
- **Voice Controls & Persistence:** Users can switch between Ethiopian Amharic and English neural voices (`Mekdes`, `Ameha`, `Ava`, `Andrew`), adjust playback speed (`0.85x`–`1.3x`), click **Stop Speaking** (or start speaking again for automatic barge-in cancellation), replay any past message (backed by `POST /api/tts`), and retain chat history in `localStorage` until **Clear Chat** is clicked.

---

## Why Multimodal Direct-Audio? (Presentation Talking Points)

1. **Lower End-to-End Latency:** Eliminates a separate cloud ASR transcription hop before LLM inference—one unified model listens and reasons in a single pass.
2. **Reduced Error Propagation:** In cascaded pipelines, an ASR mistake (e.g., homophones or technical jargon) permanently corrupts the text passed to the LLM. A multimodal model uses surrounding acoustic and conversational context jointly.
3. **Zero-Cost Bilingual Stack:** Uses the free tier of `gemini-3.5-flash-lite` via Google AI Studio paired with `edge-tts` neural Amharic/English voices and browser Web APIs (`MediaRecorder` and HTML5 `<audio>`)—ideal for prototyping and student demonstrations.

---

## Project Structure

```text
speech-to-speech-ai/
├── main.py              # FastAPI server, Gemini 3.5 Flash-Lite, edge-tts, /api/voice-chat & /api/tts
├── static/
│   └── index.html       # Single-page UI: waveform canvas, MediaRecorder, HTML5 <audio>, localStorage
├── requirements.txt     # Python dependencies
├── .env.example         # Template for GEMINI_API_KEY
├── .gitignore           # Excludes .venv, .env, and __pycache__
└── README.md            # Architecture & setup documentation
```

---

## Setup & Running Locally

### 1. Get a Free Gemini API Key
1. Visit [Google AI Studio](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key** and copy your key.

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and insert your API key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Start the Application
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open your browser to **http://127.0.0.1:8000** (or **http://localhost:8000**).

> **Note on Microphone Permissions:** Browsers only allow `getUserMedia()` microphone access on secure origins (`https://` or `http://localhost` / `http://127.0.0.1`). Always open the app using `http://127.0.0.1:8000` or `http://localhost:8000`, not `0.0.0.0`.

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the single-page web interface (`static/index.html`) |
| `GET` | `/api/health` | Returns server status, active Gemini model, `GEMINI_API_KEY` status, and neural voice catalog |
| `POST` | `/api/voice-chat` | Accepts multipart form data (`audio`, `history`, `voice_preference`, `rate`) and returns `{ user_transcript, assistant_reply, detected_language, audio_base64, voice_used, model }` |
| `POST` | `/api/tts` | Synthesizes neural MP3 `audio_base64` from JSON `{ text, language, voice_preference, rate }` for message replay |
