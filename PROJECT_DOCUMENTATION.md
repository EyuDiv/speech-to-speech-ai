# Speech-to-Speech AI Voice Assistant — Technical Project Documentation

**Course:** Fundamentals of AI  
**Model Engine:** Google Gemini (`gemini-3.5-flash-lite`) via `google-genai` Python SDK  
**Neural Speech Engine:** Microsoft `edge-tts` (Ethiopian Amharic & US English Neural Voices)  
**Application Architecture:** Single-Port FastAPI Backend + Browser Web Audio / HTML5 Audio Single-Page Application  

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

## 1. Project Overview & AI Agent Classification

### 1.1 System Purpose
This project implements a real-time, turn-based **Bilingual Speech-to-Speech Conversational AI Voice Assistant** fluent in both **Amharic (አማርኛ)** and **English**, delivered over a single HTTP origin (`main.py` serving `static/index.html`). A user speaks into a microphone via a browser interface, raw compressed audio is transmitted directly to Google's multimodal **`gemini-3.5-flash-lite`** model for automatic language detection, transcription, and reasoning, and the response is synthesized server-side into natural neural MP3 speech via **`edge-tts`** (`am-ET-MekdesNeural` / `am-ET-AmehaNeural` for Amharic; `en-US-AvaNeural` / `en-US-AndrewNeural` for English) and played immediately in an HTML5 `<audio>` player while persisting the conversation transcript in `localStorage`.

---

### 1.2 AI Agent Classification
Under classical Russell & Norvig agent taxonomy, this application is classified as a **Goal-Based Conversational AI Agent** augmented with **Episodic Conversational State (Memory)** and powered by a **Pre-Trained Multimodal Foundation Model**:

1. **Goal-Based Agent Behavior:**  
   Rather than acting solely on fixed condition–action reflexes, the agent selects its verbal output to satisfy explicit communicative goals defined in `SYSTEM_INSTRUCTION` and `AUDIO_PROMPT` in `main.py`:
   - Accurately perceive, detect language (`"am"` or `"en"`), and transcribe the user's spoken utterance (`user_transcript`, using Ge'ez script for Amharic).
   - Reason over both current acoustic input and prior dialogue context to generate a helpful, relevant answer in the user's language (`assistant_reply`).
   - Satisfy synthesis constraints (2–4 sentences maximum, conversational tone, zero markdown or special formatting symbols) so downstream neural TTS actuation succeeds cleanly.
2. **In-Context Adaptation vs. Online Weight Learning:**  
   The core cognitive engine (`gemini-3.5-flash-lite`) was trained offline via large-scale multimodal learning. At runtime, our application does **not** perform gradient updates on model parameters; instead, it achieves **context-aware adaptation** across turns through an explicit sliding conversation memory (`conversationHistory` in `static/index.html` -> `parse_history()` in `main.py`), allowing the agent to resolve follow-up queries, pronouns, and summarization requests dynamically.

---

### 1.3 PEAS Framework Analysis

| PEAS Dimension | Concrete Realization in This Codebase |
| :--- | :--- |
| **Performance Measure** | **1. Bilingual Transcription & Language Fidelity:** Accurate verbatim capture of spoken queries in `user_transcript` (Ge'ez script for Amharic, Latin text for English) and correct `detected_language` classification (`"am"` vs. `"en"`).<br>**2. Response Quality & Constraint Compliance:** Semantically accurate, context-aware answers strictly within 2–4 sentences and free of markdown artifacts.<br>**3. Turn Latency:** End-to-end round-trip time measured in `sendAudioToGemini()` via `performance.now()` and displayed on each assistant bubble.<br>**4. Reliability & UX Safety:** Graceful handling of empty recordings (`< 250 ms` or `< 120 bytes`), missing API keys (`HTTP 503`), rate limits (`HTTP 429`), and audio barge-in cancellation. |
| **Environment** | **1. Properties:** Partially observable (only the captured audio clip and recent text transcript are visible, not ambient room state or unspoken user intent), stochastic (background noise, variable microphone hardware, probabilistic LLM decoding at `temperature=0.7`), sequential (earlier dialogue turns shape later interpretation), dynamic (user can interrupt audio playback mid-sentence via `stopSpeaking()`), and continuous acoustic waveforms discretized into `webm`/`ogg`/`mp4`/`wav` blobs.<br>**2. Runtime Setting:** Single-user browser session communicating over HTTP with a local FastAPI/Uvicorn server (`127.0.0.1:8000`) connected to the Gemini API and Microsoft Edge TTS service. |
| **Actuators** | **1. Neural Vocal Output:** Server-side `edge-tts` MP3 synthesis (`am-ET-MekdesNeural`, `am-ET-AmehaNeural`, `en-US-AvaNeural`, `en-US-AndrewNeural`) returned as `audio_base64` and played via the browser's HTML5 `<audio id="ttsAudioPlayer">` element with configurable `playbackRate` (`#rateSelect`).<br>**2. Visual Transcript & Persistence:** Live chat bubbles (`appendAndPersistMessage()`), language badges (`AM · አማርኛ` / `EN`), latency tags, thinking indicator (`showThinkingBubble()`), per-turn **Replay** buttons, and `localStorage` persistence.<br>**3. Visual Feedback:** HTML5 `<canvas>` waveform visualizer (`renderWaveformLoop()`), pulsing ring indicators (`.mic-stage`), status badge (`#statusPill`), and alert banners (`#setupBanner`, `#errorBanner`). |
| **Sensors** | **1. Acoustic Input:** Microphone stream captured via `navigator.mediaDevices.getUserMedia()` (with `echoCancellation`, `noiseSuppression`, and `autoGainControl` enabled) and encoded by `MediaRecorder`.<br>**2. Spectral Sensor:** Web Audio API `AnalyserNode` (`fftSize = 256`, `smoothingTimeConstant = 0.78`) sampling real-time frequency bins.<br>**3. Control Inputs:** Pointer events (`Hold to Talk` via `pointerdown`/`pointerup`/`pointercancel` and `setPointerCapture`; `Toggle Mic` click), `Space` keyboard shortcuts, neural voice selector (`#voiceSelect`), `#stopSpeakingBtn`, `#clearChatBtn`, and `#autoSpeakCheckbox`. |

---

### 1.4 Architectural Justification: Multimodal Direct-Audio vs. Cascaded Pipeline

A traditional voice assistant relies on a **three-stage cascaded pipeline**:

```text
User Speech -> [Stage 1: Standalone ASR Model] -> Raw Text -> [Stage 2: Text-Only LLM] -> Text -> [Stage 3: Cloud TTS] -> Audio
```

Our implementation replaces Stages 1 and 2 with **Native Multimodal Audio Inference** using `gemini-3.5-flash-lite`, paired with **Neural Cloud Speech Synthesis** (`edge-tts`) for Stage 3:

| Comparison Criterion | Traditional Cascaded Pipeline (`ASR -> LLM -> TTS`) | Implemented Multimodal Architecture (`Audio -> Gemini 3.5 Flash-Lite -> edge-tts`) |
| :--- | :--- | :--- |
| **Network & Inference Hops** | Requires separate ASR API/model execution before the LLM can even begin reasoning. | Performs acoustic understanding, language detection, transcription, and response generation in **one unified `generate_content` API call**. |
| **Error Propagation** | ASR errors (homophones, code-switching, low-resource languages like Amharic) permanently corrupt the text sent to the LLM. | `gemini-3.5-flash-lite` attends jointly to raw audio features (`types.Part.from_bytes`) and conversation history, handling both Amharic and English reliably. |
| **Voice Quality & Language Support** | Browser `speechSynthesis` lacks consistent Amharic voices across platforms; external paid TTS adds cost. | `edge-tts` provides consistent, natural neural voices (`am-ET-MekdesNeural`, `am-ET-AmehaNeural`, `en-US-AvaNeural`, `en-US-AndrewNeural`) across all browsers via standard MP3 playback. |
| **Cost & Deployment Footprint** | Often requires hosting/paying for multiple models or external ASR + TTS cloud endpoints. | Uses the free tier of `gemini-3.5-flash-lite` paired with `edge-tts` and zero-cost native browser APIs (`MediaRecorder`, HTML5 `<audio>`). |

---

## 2. End-to-End System Architecture & Data Flow

The diagram below traces a complete conversational turn across the browser frontend (`static/index.html`), the FastAPI backend (`main.py`), and the Gemini API:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Browser Frontend (static/index.html)
    participant WebAudio as MediaRecorder + AnalyserNode
    participant API as FastAPI Backend (main.py)
    participant Gemini as Gemini API (gemini-3.5-flash-lite)
    participant EdgeTTS as edge-tts Neural Voices
    participant Player as HTML5 &lt;audio&gt; Player

    User->>UI: Press & hold (or toggle) "Start Speaking" / Space
    UI->>Player: stopSpeaking() [Barge-in cancellation]
    UI->>WebAudio: getUserMedia({ audio: true })
    loop Every animation frame while listening
        WebAudio-->>UI: getByteFrequencyData() -> 44-bar Canvas waveform
    end
    User->>UI: Release button (or click "Stop & Send")
    WebAudio-->>UI: onstop -> Blob (audio/webm|ogg|mp4) + stop tracks
    UI->>API: POST /api/voice-chat (audio + history + voice_preference)
    API->>API: Validate bytes (<= 20 MB), normalize MIME, parse history (max 12)
    API->>Gemini: run_in_threadpool -> generate_content(history + audio Part)
    Gemini-->>API: JSON { user_transcript, assistant_reply, detected_language }
    API->>API: clean_spoken_text() + normalize_detected_language() + resolve_tts_voice()
    API->>EdgeTTS: synthesize_speech_base64(reply, voice) -> MP3 stream
    EdgeTTS-->>API: Base64 MP3 string (audio_base64)
    API-->>UI: 200 OK VoiceChatResponse JSON
    UI->>UI: Save to localStorage + render bubbles + cache audio
    UI->>Player: playAudioBase64(audio_base64) via Blob Object URL
    Player-->>User: Natural Amharic or English neural speech output
```

### Step 1: Perception / Input (`static/index.html`)
1. **Interaction & Barge-In Guard:**  
   When the user initiates speech via `#micBtn` (in either **Hold to Talk** mode using `pointerdown` with `setPointerCapture` and `pointerup`/`pointercancel`, or **Toggle Mic** mode, or the `Space` key), `startRecording()` first checks browser support (`navigator.mediaDevices.getUserMedia` and `MediaRecorder`) and immediately calls `stopSpeaking()`. This implements **barge-in**, canceling any ongoing assistant speech so the microphone does not record the user's own speakers.
2. **Audio Acquisition & Codec Selection:**  
   `getUserMedia()` requests audio with `echoCancellation: true`, `noiseSuppression: true`, and `autoGainControl: true`. `getSupportedAudioMimeType()` probes `MediaRecorder.isTypeSupported()` in priority order:
   - `audio/webm;codecs=opus`
   - `audio/webm`
   - `audio/ogg;codecs=opus`
   - `audio/ogg`
   - `audio/mp4` (Safari fallback)
3. **Chunked Buffering & Real-Time Frequency Visualization:**  
   `mediaRecorder.start(100)` collects audio slices every `100 ms` in `recordedChunks`. Concurrently, an `AudioContext` connects `createMediaStreamSource(mediaStream)` into an `AnalyserNode` (`fftSize = 256`, `smoothingTimeConstant = 0.78`). On every frame of `requestAnimationFrame(renderWaveformLoop)`, `analyser.getByteFrequencyData(frequencyData)` drives 44 rounded bars on `#waveformCanvas` weighted toward the center frequencies, while CSS `.pulse-ring` animations pulse around `#micBtn`.
4. **Release, Cleanup & Minimum-Capture Validation:**  
   On `stopRecording()`, `mediaRecorder.onstop` constructs `new Blob(recordedChunks, { type: actualMime })`, immediately releases hardware resources in `cleanupAudioResources()` (stopping all `MediaStream` tracks and closing `AudioContext` so the browser microphone indicator turns off), and guards against accidental taps (`durationMs < 250 || audioBlob.size < 120`).

---

### Step 2: Transport & Preprocessing (`static/index.html` -> `main.py`)
1. **Client Packaging:**  
   `sendAudioToGemini(audioBlob, mimeType)` transitions the UI to `"thinking"` state (`showThinkingBubble()`), derives the matching file extension via `extensionFromMime()`, and builds a `FormData` payload containing:
   - `audio`: the binary recording (`voice-input.<ext>`).
   - `history`: `JSON.stringify(conversationHistory.slice(-12))`.
   - `voice_preference`: active neural voice selection from `#voiceSelect` (e.g., `am-ET-MekdesNeural`).
   - `rate`: `"+0%"` (playback rate is applied dynamically on the client `<audio>` element).
   It then sends an asynchronous `POST /api/voice-chat` via `fetch()`.
2. **Server Ingestion & Validation:**  
   In `main.py`, `voice_chat(audio: UploadFile = File(...), history: str = Form("[]"), voice_preference: str = Form("am-ET-MekdesNeural"), rate: str = Form("+0%"))` reads the raw payload (`await audio.read()`) and enforces two safety checks:
   - Non-empty payload (`HTTP 400` if empty).
   - Size ceiling of `MAX_AUDIO_BYTES = 20 * 1024 * 1024` (Gemini's 20 MB inline data threshold, returning `HTTP 413` if exceeded).
3. **MIME-Type Normalization (`resolve_audio_mime_type`):**  
   Browsers often include codec suffixes (e.g., `audio/webm;codecs=opus`) or OS aliases (e.g., `audio/x-wav`, `video/webm`). `resolve_audio_mime_type()` strips parameters at `;` (`content_type.split(";", 1)[0].strip().lower()`), normalizes against `MIME_ALIASES`, falls back to `EXTENSION_TO_MIME` using the uploaded filename extension, and defaults to `"audio/webm"`.
4. **Binary Multimodal Packaging:**  
   Inside `generate_voice_reply()`, the normalized audio bytes are wrapped directly into a `google.genai.types.Part` object without saving temporary audio files to disk:
   ```python
   current_turn = types.Content(
       role="user",
       parts=[
           types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
           types.Part.from_text(text=AUDIO_PROMPT),
       ],
   )
   ```

---

### Step 3: Cognitive Processing & Reasoning (`main.py`)
1. **Non-Blocking Threadpool Dispatch & Client Caching:**  
   Because `client.models.generate_content()` in `google-genai` is synchronous I/O, `voice_chat()` offloads `generate_voice_reply()` via FastAPI's `await run_in_threadpool(...)` so the ASGI event loop stays unblocked. `get_gemini_client()` loads `.env` via `python-dotenv`, validates `GEMINI_API_KEY`, and reuses a cached `genai.Client` instance as long as the active key has not changed.
2. **Prompt Engineering for Bilingual Spoken Delivery:**  
   `SYSTEM_INSTRUCTION` and `AUDIO_PROMPT` instruct `gemini-3.5-flash-lite` to understand and respond in both Amharic and English (explicitly prohibiting refusal of Amharic):
   - **Automatic Language Matching:** Detects whether the user spoke Amharic (`"am"`) or English (`"en"`), transcribes Amharic in Ge'ez script (`ፊደል`), and replies fluently in that same language.
   - **Length Constraint:** 2 to 4 sentences maximum per turn to keep spoken dialogue natural and responsive.
   - **Plain-Text Formatting Constraint:** Strictly forbids markdown, asterisks, bullet points, numbered lists, hashtags, backticks, or emojis so the neural TTS engine reads cleanly.
   - **Acoustic Edge-Case Handling:** Instructs the model to return `user_transcript = ""` and politely ask the user to repeat themselves if the audio contains silence or unintelligible noise.
3. **Structured Output Enforcement (`GeminiVoiceOutput`):**  
   `types.GenerateContentConfig` sets:
   - `system_instruction=SYSTEM_INSTRUCTION`
   - `response_mime_type="application/json"`
   - `response_schema=GeminiVoiceOutput`
   - `temperature=0.7`
   
   `GeminiVoiceOutput` is a Pydantic `BaseModel` defining `user_transcript: str`, `assistant_reply: str`, and `detected_language: Literal["am", "en"]`. Constraining Gemini's decoding to this schema guarantees transcription, language detection, and conversational reasoning in one call. `parse_gemini_output()` checks `response.parsed`, validates `response.text` via `GeminiVoiceOutput.model_validate_json()`, and includes fallback JSON/plain-text extraction if a fenced block ever occurs.

---

### Step 4: Context & Memory Management (`static/index.html` & `main.py`)
1. **Client-Side State Store & `localStorage` Persistence:**  
   `static/index.html` keeps an in-memory array `conversationHistory` of alternating objects (`{ role: "user" | "assistant", text: "..." }`) and persists UI message records (`storedMessages`) in `localStorage` under `CHAT_STORAGE_KEY` (`VOICE_STORAGE_KEY` also persists the chosen neural voice). Importantly, `conversationHistory` turns are appended **only when both `userText && aiReply` are non-empty**, preventing silent/inaudible recordings from desynchronizing user/model turn pairs. On page reload, `restoreChatFromStorage()` re-renders messages and calls `rebuildConversationHistoryFromStored()`. Clicking **Clear Chat** cancels playback, clears `sessionAudioCache`, wipes `localStorage`, and resets `conversationHistory = []`.
2. **Stateless Server Injection & Sliding Window:**  
   FastAPI remains stateless across requests: each `/api/voice-chat` call receives up to the most recent 12 turns (`conversationHistory.slice(-12)` on the client; `parsed[-MAX_HISTORY_TURNS:]` with `MAX_HISTORY_TURNS = 12` on the server) to bound token count and latency.
3. **Role Mapping into Gemini `Content` Objects:**  
   `parse_history()` validates the JSON array, skips empty entries, maps `"assistant"` / `"model"` to Gemini's `"model"` role and `"user"` to `"user"`, constructs `types.Content(role=gemini_role, parts=[types.Part.from_text(text=text)])`, and prepends them before the current audio turn:
   ```python
   contents = [*history_contents, current_turn]
   ```

---

### Step 5: Post-Processing & Action/Output (`main.py` -> `static/index.html`)
1. **Deterministic Text Sanitization & Language Guard:**  
   `clean_spoken_text()` strips stray markdown syntax (` ``` `, `` ` ``, `*`, `_`, `~`, `#`, `- `, `• `, `1. `) while preserving Ethiopic/Ge'ez characters (`\u1200-\u137F`) and normal punctuation, supplying a polite fallback string if empty. Next, `normalize_detected_language()` verifies via `ETHIOPIC_SCRIPT_RE` (`[\u1200-\u137F]`) that any Amharic transcript or reply is routed to `"am"` even if the model omitted the flag.
2. **Neural Speech Synthesis (`edge-tts`):**  
   `resolve_tts_voice()` maps the user's `#voiceSelect` gender preference (`VOICE_CATALOG` and `DEFAULT_VOICES`) onto `am-ET-MekdesNeural` / `am-ET-AmehaNeural` for Amharic or `en-US-AvaNeural` / `en-US-AndrewNeural` for English. `synthesize_speech_base64()` streams MP3 audio chunks asynchronously via `edge_tts.Communicate(text, voice=voice, rate=...).stream()` into an in-memory `io.BytesIO` buffer and encodes the MP3 bytes as Base64 (`audio_base64`).
3. **JSON Delivery, Transcript Display & Replay Cache:**  
   `voice_chat()` returns `VoiceChatResponse` (`user_transcript`, `assistant_reply`, `detected_language`, `audio_base64`, `voice_used`, `model`). The frontend removes the thinking indicator, renders the user and assistant bubbles with language badges (`AM · አማርኛ` / `EN`), voice name, and latency (`latencySec`), caches `audio_base64` in `sessionAudioCache`, and persists text metadata in `localStorage`. Clicking **Replay** (`replayMessage()`) plays cached audio immediately if the voice matches, or calls `POST /api/tts` to synthesize MP3 audio on demand for reloaded history or switched voices.
4. **HTML5 `<audio>` Playback (`playAudioBase64()`):**  
   If `#autoSpeakCheckbox` is checked, `playAudioBase64(audioBase64, voiceUsed)` decodes the Base64 MP3 into a `Blob` (`audio/mpeg`), binds an Object URL to `<audio id="ttsAudioPlayer">`, applies `playbackRate` from `#rateSelect` (`0.85x`–`1.3x`), enables `#stopSpeakingBtn`, transitions `#waveformCanvas` into the cyan `"speaking"` animation state, and revokes the Object URL cleanly on `onended`, `onerror`, or `stopSpeaking()`.

---

## 3. Technologies, Libraries & APIs Used

### 3.1 Backend Stack (`requirements.txt` & `main.py`)

| Component | Package / Version Spec | Exact Role & Architectural Necessity |
| :--- | :--- | :--- |
| **FastAPI** | `fastapi>=0.115.0` | Asynchronous ASGI web framework exposing `GET /`, `GET /api/health`, `/static` asset mounting, `POST /api/voice-chat`, and `POST /api/tts`. Provides automatic multipart upload parsing (`UploadFile`, `Form`), Pydantic response serialization, HTTP exception handling, and `run_in_threadpool` concurrency. |
| **Uvicorn** | `uvicorn[standard]>=0.32.0` | High-performance ASGI server hosting both the static frontend and REST API endpoints on a single port (`8000`), avoiding CORS configuration issues and simplifying local deployment. |
| **Google Gen AI SDK** | `google-genai>=1.0.0` | Official unified Python SDK for Gemini (`from google import genai`, `types`, `errors`). Used to instantiate `genai.Client`, construct binary audio `types.Part.from_bytes` + multi-turn `types.Content` payloads, call `client.models.generate_content(model="gemini-3.5-flash-lite", ...)`, and catch `genai_errors.APIError`. |
| **edge-tts** | `edge-tts>=7.0.0` | Asynchronous Python client for Microsoft Edge neural TTS voices (`edge_tts.Communicate`). Synthesizes natural Ethiopian Amharic (`am-ET-MekdesNeural`, `am-ET-AmehaNeural`) and English (`en-US-AvaNeural`, `en-US-AndrewNeural`) MP3 streams directly in memory. |
| **Pydantic** | `pydantic>=2.9.0` | Defines `GeminiVoiceOutput` (passed directly as `response_schema` to constrain Gemini's JSON decoding), `VoiceChatResponse`, `TTSRequest`, and `TTSResponse`. |
| **python-dotenv** | `python-dotenv>=1.0.1` | Loads `GEMINI_API_KEY` securely from `.env` (`load_dotenv(dotenv_path=ENV_PATH, override=False)`) so credentials remain outside source control (`.gitignore`). |
| **python-multipart** | `python-multipart>=0.0.12` | Required runtime dependency for FastAPI to parse `multipart/form-data` requests containing both the binary `audio` file blob and `history` form field. |

### 3.2 Frontend Stack (`static/index.html`)

| Browser Web API | Key Primitives Used | Exact Role & Architectural Necessity |
| :--- | :--- | :--- |
| **Media Capture & Streams + MediaRecorder API** | `navigator.mediaDevices.getUserMedia()`, `MediaRecorder`, `isTypeSupported()`, `Blob` | Captures user microphone audio with browser echo cancellation/noise suppression and encodes it into compact WebM/OGG/MP4 binary blobs ready for Gemini ingestion without external plugins. |
| **Web Audio API + HTML5 Canvas** | `AudioContext`, `createMediaStreamSource()`, `AnalyserNode`, `getByteFrequencyData()`, `requestAnimationFrame()` | Extracts real-time FFT frequency bins (`fftSize = 256`) during microphone capture to render the live 44-bar audio waveform on `#waveformCanvas`, providing immediate visual confirmation across idle, listening, thinking, and speaking states. |
| **HTML5 `<audio>` & Blob Object URLs** | `<audio id="ttsAudioPlayer">`, `atob()`, `Uint8Array`, `Blob("audio/mpeg")`, `URL.createObjectURL()` | Decodes Base64 MP3 payloads returned by `edge-tts` into client-side audio blobs for automatic playback, speed control (`playbackRate`), instant barge-in interruption, and session/persisted message replay. |
| **Web Storage (`localStorage`) & Fetch** | `localStorage`, `fetch()`, `FormData`, `setPointerCapture()`, `performance.now()` | Persists bilingual transcript history and voice selection across page reloads, handles non-blocking binary uploads to `/api/voice-chat` and JSON requests to `/api/tts`, and provides Hold-to-Talk/Toggle/Spacebar controls. |

---

## 4. Limitations, Error Handling & Future Improvements

### 4.1 Implemented Error Handling & Defensive Safeguards

| Failure Scenario | Detection Layer | Implemented Recovery / User Experience |
| :--- | :--- | :--- |
| **Missing or Placeholder API Key (`GEMINI_API_KEY`)** | Backend (`get_api_key()`, `get_gemini_client()`) + Frontend (`checkBackendHealth()`) | Server starts cleanly without crashing on import. `GET /api/health` returns `api_key_configured: false` so the UI displays `#setupBanner` with setup steps; `POST /api/voice-chat` returns `HTTP 503` with actionable instructions. |
| **Invalid / Unauthorized Key (`401` / `403`)** | Backend (`voice_chat` catching `genai_errors.APIError`) | Maps `401`/`403` into a clean `HTTP 401`/`403` JSON error: `"Invalid or unauthorized Gemini API key. Check GEMINI_API_KEY in .env."`, displayed inside `#errorBanner`. |
| **Gemini Rate Limit / Free-Tier Quota (`429`)** | Backend (`voice_chat` catching `genai_errors.APIError`) | Translates upstream `429` into `"Gemini API rate limit reached. Please wait a moment and try again."` so the UI resets cleanly to `"idle"` instead of hanging. |
| **Empty, Too-Short, or Oversized Audio** | Client (`onstop`) + Backend (`voice_chat`) | Recordings under `250 ms` or `120 bytes` are stopped client-side with a `"Recording was too short"` prompt. Empty uploads return `HTTP 400`; recordings over `20 MB` return `HTTP 413`. |
| **Malformed History or Empty/Unstructured LLM Output** | Backend (`parse_history()`, `parse_gemini_output()`) | Invalid `history` JSON yields `HTTP 400`. Empty Gemini text yields `HTTP 502`. If structured JSON parsing fails, `parse_gemini_output()` attempts fenced-JSON stripping and plain-text fallback before sanitizing via `clean_spoken_text()`. |
| **Microphone Permissions & Hardware Errors** | Client (`startRecording()` `try/catch`) | Distinct user messages for `NotAllowedError`/`PermissionDeniedError` (permissions blocked), `NotFoundError` (no mic connected), and non-secure contexts (`getUserMedia` unavailable). Always invokes `cleanupAudioResources()` in error paths. |
| **TTS Synthesis or Playback Failure** | Backend (`synthesize_speech_base64()`) + Client (`playAudioBase64()`) | Upstream `edge-tts` failures raise `HTTP 502` with voice diagnostics. Browser autoplay blocks (`NotAllowedError`) display an inline prompt so the user can click **Replay** cleanly. |

---

### 4.2 Known System Limitations
1. **Half-Duplex Turn Latency:** Because `MediaRecorder` sends a completed audio `Blob` only after the user releases/stops recording, `generate_content` waits for the full JSON response, and `edge-tts` completes MP3 synthesis before playback begins, end-to-end latency is typically 1.5–4 seconds rather than sub-second streaming.
2. **External TTS Network Dependency:** Unlike offline browser `speechSynthesis`, `edge-tts` requires outbound network connectivity to Microsoft's neural TTS endpoint during synthesis.
3. **Hard-Windowed LLM Context:** Although UI messages persist in `localStorage`, LLM prompt memory sent to Gemini is capped at `MAX_HISTORY_TURNS = 12` (6 user–assistant exchanges) to bound token usage and latency.
4. **20 MB Inline Audio Cap & Secure-Origin Constraint:** Inline `Part.from_bytes` supports recordings up to `20 MB` (requiring the Gemini Files API for longer audio), and browser security policies block `getUserMedia()` on non-HTTPS origins other than `localhost` / `127.0.0.1`.

---

### 4.3 Future Improvements
1. **Gemini Multimodal Live API (Bidirectional WebSocket Streaming):** Upgrade from HTTP `POST` request/response to full-duplex WebSockets streaming raw PCM audio frames bidirectionally, enabling real-time model audio output and natural mid-sentence interruptions.
2. **Automatic Voice Activity Detection (VAD):** Use RMS energy thresholds on the existing `AnalyserNode` buffer (`getByteTimeDomainData`) to detect speech start and end-of-utterance silence automatically, enabling hands-free continuous conversation without holding or toggling a button.
3. **Server-Side Persistent Sessions & Memory Summarization:** Persist dialogue threads in a lightweight database (e.g., SQLite) keyed by session ID and periodically compress older turns into a running summary so long-term context is preserved beyond the 12-turn window.
4. **Chunked Streaming Audio Playback:** Stream `edge-tts` MP3 chunks over WebSockets or HTTP chunked responses into a MediaSource buffer so audio playback starts on the first sentence before synthesis of the full reply finishes.
