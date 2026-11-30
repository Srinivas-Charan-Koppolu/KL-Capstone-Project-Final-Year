# Multilingual Live Audio Translation System — Complete End-to-End Project Documentation

This document describes the project we have built so far, including the frontend, Flask backend, room and participant management, audio-processing pipeline, translation, speech synthesis, WebSocket communication, and the complete journey of an audio chunk from one participant's microphone to the other participants' browsers.

The focus is on the current implementation and its intended architecture, without introducing a new translation pipeline or changing the existing design.

## 1. Project overview

The application is a real-time, room-based multilingual audio translation system. Participants join a shared conversation, select the language in which they want to receive translated speech, and speak through their microphones.

The system captures the speaker's audio in small chunks, transcribes the audio, translates the transcript into the languages currently required by participants, generates spoken audio for each translation, and delivers the correct translation to each participant.

For example, imagine three participants in the same room:

[Young Asian man using laptop online.](https://images.openai.com/static-rsc-4/mcR-KujUN8ilT9QtYXkcmYDl_WS-9SRyWRKQFD4uIYO4p-n-l-CoF6LAMn46nvvd0TRNpBJ86C4mRauysslrASr55WOKoEcsEvbZg8NoDPA8Jp9UGQMggRg9SSZTcX7g65ouBYS9dzRxGeDuR-_PuMoqgkMpaauD9DERybbA34IVEUI41DdMazMw9e_VaB1r?purpose=inline)

Participant A

Speaks in English

Wants Telugu

[【完全在宅×AI業務支援】生成AIで建設業の業務改善に貢献！共に成長しませんか？ | 株式会社キョウエイ | 在宅ワーク・内職の求人・アルバイト情報なら主婦のためのママワークス](https://images.openai.com/static-rsc-4/OxA0n8--1K62WCQt3Co0vNEDzq1cLBzAETsBlIoq-fbyLIgz8k9-_A_a_m6L-XCXb1f-mXoRxVoQTgplo3Kz4PfijCyIEDiJ3Cy56zUAvyAb9gl2kFUdobtOJhEvsZwvmPl4KaIO_Fn98J0dX5XcDZLFT3AqffZyv3hVJ5KYc5w?purpose=inline)

Participant B

Receives the shared conversation

Wants Hindi

[Young casually clothed man having video call while working at home office](https://images.openai.com/static-rsc-4/VwVzDp44XKaIU_i2uJgbGWW-Hjr-B2GeVWPUBrOMlua0_OPaxYR5Z8qksHs80YBoKRDxkX8IVFCkBAAz-WKSVnOFoPMjASH3kUwDUxOgWYQieC9E8f7a3FiIKrXh8RpR0hzkBn1KgV5uXTBmaBFDciDI_uMW38J2hZQi-8V1pws6vgcwb3PPHSK-fojsHK1z?purpose=inline)

Participant C

Receives the shared conversation

Wants Tamil

When Participant A speaks, the backend derives the required target languages from the room registrations. It processes the audio once, obtains the transcript, generates Telugu, Hindi, and Tamil translations, and synthesizes the translated text into audio for those languages.

Each participant receives the output corresponding to their selected language.

The architecture is designed to avoid running a separate transcription-and-translation pipeline for every recipient.

## 2. Technology stack

| Component               | Technology                      | Responsibility                               |
| ----------------------- | ------------------------------- | -------------------------------------------- |
| Frontend                | HTML5, CSS, JavaScript          | Registration, microphone, conversation UI    |
| Real-time communication | Socket.IO client                | Sends audio chunks and receives results      |
| Backend                 | Python, Flask                   | HTTP routes and application entry point      |
| Real-time backend       | Flask-SocketIO                  | WebSocket-style event communication          |
| Audio capture           | Browser Media APIs              | Microphone input and audio chunk creation    |
| Audio conversion        | FFmpeg                          | Converts audio to mono, 16 kHz WAV           |
| Speech recognition      | Whisper through `pywhispercpp`  | Audio-to-text transcription                  |
| Translation             | OpenRouter API                  | Translates text into multiple languages      |
| Speech synthesis        | Microsoft Edge TTS (`edge-tts`) | Generates spoken translated audio            |
| Participant state       | `RoomManager`                   | Tracks participants and language preferences |
| Output transport        | JSON and Base64                 | Transfers translated text and audio          |

The current implementation is primarily in-memory. Participant registrations and conversation cards are not being persisted in a database in the architecture described here.

## 3. Current project structure

The principal files and their responsibilities are:

```
multilingual-translation/
|
|-- app.py
|   |-- Flask application
|   |-- Socket.IO event handlers
|   |-- Participant registration
|   |-- Audio upload endpoint
|   |-- Audio chunk processing and delivery
|
|-- room.py
|   |-- RoomManager
|   |-- Participant registration state
|   |-- Required-language discovery
|   |-- Recipient selection
|
|-- pipeline.py
|   |-- Config
|   |-- InputData
|   |-- OutputData
|   |-- PreCompute
|   |-- Model
|   |-- Whisper transcription
|   |-- OpenRouter translation
|   |-- Edge TTS synthesis
|
|-- index.html
|   |-- Participant registration screen
|   |-- Microphone controls
|   |-- Audio chunk capture
|   |-- Conversation display
|   |-- Translation text and audio playback
|
|-- requirements.txt
|   |-- Python dependencies
|
|-- .env
    |-- Environment configuration and API secrets
```

This is the logical structure of the current implementation. It does not imply that every file or configuration entry has been verified from the actual local repository.

## 4. Frontend implementation — `index.html`

The frontend is a standalone HTML file using CSS and JavaScript. It is not a React application.

It is responsible for capturing microphone audio, communicating with Flask-SocketIO, and displaying the shared translated conversation.

### 4.1 Registration screen

Before the microphone starts, a participant provides:

- Their display name.
- Their preferred target language.

The current supported language codes are:

| Code | Language  |
| ---- | --------- |
| `en` | English   |
| `te` | Telugu    |
| `hi` | Hindi     |
| `ta` | Tamil     |
| `kn` | Kannada   |
| `ml` | Malayalam |
| `fr` | French    |
| `es` | Spanish   |
| `de` | German    |
| `ja` | Japanese  |
| `zh` | Chinese   |

The frontend sends a registration event similar to:

```
socket.emit("register", {
    name: participantName,
    target_language: targetLanguage,
    room_id: "main_room"
});
```

The backend validates the registration and responds with `registration_result`.

The frontend should start microphone capture only after successful registration. This ensures the backend knows the participant's target language before processing their audio.

### 4.2 Two-column workspace

The main screen has two sections.

Microphone activity

Left column

- Start and stop microphone
- Capture status
- Chunk and processing activity
- Participant's outgoing audio

Shared conversation

Right column

- Original transcript
- Translated text
- Language identification
- Translated audio playback

On smaller screens, the columns stack vertically using responsive CSS.

### 4.3 Microphone capture

The browser uses the media APIs:

- `navigator.mediaDevices.getUserMedia()` to request microphone access.
- `AudioContext` to process audio.
- `ScriptProcessorNode` to receive audio buffers.

The capture flow is:

1. The participant grants microphone permission.
2. The browser receives audio samples from the microphone.
3. Samples are accumulated into a buffer.
4. When approximately two seconds of audio are available, a chunk is created.
5. The chunk is encoded as a mono PCM16 WAV file.
6. The WAV bytes are converted to Base64.
7. The frontend emits an `audio_chunk` event to the backend.

The current implementation uses a `ScriptProcessorNode` with a buffer size of 4096 samples. It works as a straightforward initial implementation, although `AudioWorklet` would be a more modern option for a future optimization.

### 4.4 Audio chunk format

The browser creates WAV audio containing:

- A RIFF/WAVE header.
- One audio channel.
- PCM 16-bit samples.
- The browser's actual audio-context sample rate.

The browser does not necessarily capture audio at 16 kHz. The backend uses FFmpeg to convert the incoming audio to 16 kHz mono before transcription.

A chunk event contains metadata similar to this:

```
{
    room_id: "main_room",
    chunk_number: 1,
    captured_at: "2026-10-10T10:30:00.000Z",
    elapsed_ms: 2000,
    audio_base64: "..."
}
```

The actual Base64 value contains the WAV audio bytes.

Important design decision: the frontend does not send `target_language` with every audio chunk. The backend already knows each participant's target language from registration and determines the required languages from the room.

### 4.5 Capture timestamps and chronological display

Each chunk records its capture time and sequence number.

These are important because audio processing takes time. For example:

- Chunk 1 is captured at 10:00:00.
- Chunk 2 is captured at 10:00:02.
- Chunk 2 finishes translation before Chunk 1.

If the UI simply appends messages when processing finishes, Chunk 2 could appear first even though it was captured later.

The frontend therefore sorts conversation cards by capture timestamp and chunk number rather than relying only on processing completion order.

This provides a chronological display, although it does not itself reconcile overlapping speech or correct transcription errors across chunks.

### 4.6 Conversation cards and audio playback

Each conversation card can display:

- Speaker identification.
- The source chunk number.
- The original transcription.
- The target language.
- The translated text.
- A play control for the translated audio.

The frontend receives audio encoded as Base64 and can play it through a data URL such as:

```
const audioUrl = `data:audio/mpeg;base64,${audioBase64}`;
const audio = new Audio(audioUrl);

audio.play();
```

The backend-generated audio is MP3, even though the original microphone chunks are WAV.

The UI also listens for room status, connection state, processing errors, and translated chunk events.

### 4.7 Frontend-to-backend events

| Event                 | Direction           | Purpose                                       |
| --------------------- | ------------------- | --------------------------------------------- |
| `register`            | Frontend → Backend  | Register participant and preferences          |
| `registration_result` | Backend → Frontend  | Report registration success or failure        |
| `audio_chunk`         | Frontend → Backend  | Submit microphone audio and metadata          |
| `chunk_result`        | Backend → Sender    | Return the sender's language-specific result  |
| `translated_chunk`    | Backend → Recipient | Deliver the result for a recipient's language |
| `chunk_error`         | Backend → Frontend  | Report chunk-processing errors                |
| `room_status`         | Backend → Room      | Update participant and language information   |
| `connect`             | Socket.IO lifecycle | Report socket connection                      |
| `disconnect`          | Socket.IO lifecycle | Handle participant disconnection              |

The exact fields of the event payloads should remain consistent between the frontend and backend.

## 5. Room and participant management — `room.py`

The `RoomManager` is responsible for tracking who is connected and which language each participant wants.

It keeps a dictionary of participants, using the Socket.IO session ID as the key.

Each participant record contains:

```
{    "socket_id": "...",    "name": "Participant A",    "target_language": "te",    "room_id": "main_room"}
```

### 5.1 Registration

The `register()` method:

1. Validates the socket ID.
2. Validates the participant name.
3. Validates the target language value is present.
4. Normalizes the language code to lowercase.
5. Assigns the default room if no room is supplied.
6. Checks that the room is the currently supported `main_room`.
7. Stores the participant.

The manager uses a thread lock so that concurrent socket events do not modify the participant dictionary unsafely.

The `RoomManager` validates that the language code is nonempty, while the Flask application checks whether the language is supported by `Config.LANGUAGES`.

### 5.2 Required target languages

The `get_required_languages()` method returns the unique set of languages requested by participants in the room.

For example, suppose the registrations are:

```
Participant A: Telugu
Participant B: Hindi
Participant C: Telugu
Participant D: Tamil
```

The required-language list is:

```
["hi", "ta", "te"]
```

Telugu appears only once, even though two participants want it.

This is the key to the multilingual processing design: generate each target-language translation once per processed chunk, then distribute it to all participants who need it.

### 5.3 Recipient selection

The `get_recipients()` method finds participants matching a target language and room. It can optionally exclude a particular socket ID.

The backend uses this method after processing to decide which participant should receive each translation.

For example:

```
Telugu output → Telugu subscribers
Hindi output  → Hindi subscribers
Tamil output  → Tamil subscribers
```

It is not necessary to generate a separate Telugu translation for every Telugu subscriber.

### 5.4 Disconnection

When a socket disconnects, the backend removes the participant using `unregister()`.

The room status is then broadcast again so the remaining participants receive an updated participant list and required-language list.

### 5.5 Current room limitation

Although room membership is represented by a `room_id`, the current `RoomManager` implementation supports only the configured room, `main_room`.

It is not yet a general multi-room conferencing system. Supporting multiple independent rooms would require removing that single-room restriction and ensuring language discovery, processing, and delivery are all scoped to the correct room.

## 6. Backend implementation — `app.py`

The Flask application is the orchestration layer between the frontend, room manager, and translation pipeline.

Its main responsibilities are:

- Serve the HTML page.
- Accept HTTP audio uploads.
- Establish Socket.IO connections.
- Register participants.
- Collect the room's required languages.
- Process incoming audio chunks.
- Distribute translated results to the correct recipients.
- Handle errors and disconnections.

### 6.1 Application initialization

The backend initializes Flask and Flask-SocketIO, creates one `RoomManager`, and initializes the pipeline's `PreCompute` and `Model` objects.

The current configuration uses:

```
socketio = SocketIO(    app,    async_mode="threading",    cors_allowed_origins=None,    max_http_buffer_size=2 * 1024 * 1024)
```

This configures Socket.IO to use threading and sets a 2 MiB maximum incoming message buffer. The browser's Base64 audio payload must fit within that limit, including its encoding and metadata overhead.

The application also uses a lock around model processing because the same model instance is shared between incoming audio requests.

### 6.2 Shared processing function

The `process_audio()` helper receives audio bytes and the target-language list.

Conceptually:

```
def process_audio(audio_bytes, target_languages):    with model_lock:        result = model.run(            InputData(                audio=audio_bytes,                target_languages=target_languages            )        )    return result
```

The exact return shape in the current implementation is unpacked into the transcript, translations, and audio bytes by language.

The lock prevents two incoming chunks from using the shared model concurrently. The trade-off is that chunks wait in line while other chunks are processed.

This is a simple concurrency-safety measure, not yet a scalable job queue.

### 6.3 HTTP routes

The backend has two main HTTP routes.

`GET /`

Serves `index.html`.

`POST /`

Accepts an audio upload and a single target language. It validates the uploaded file and language, runs the pipeline, and returns the result.

The route can return JSON for AJAX-style requests or render a template response for regular form submissions.

This HTTP route is separate from the room-based live flow. It provides a single-language upload path and should not be confused with the continuous microphone streaming interface.

### 6.4 Socket registration handler

When the frontend emits `register`, the backend:

1. Reads the name, target language, and room ID.
2. Validates the required fields and supported language.
3. registers the participant with `RoomManager`.
4. Adds the socket to the corresponding Socket.IO room.
5. Sends `registration_result` to that participant.
6. Broadcasts `room_status` to the room.

The room status contains information such as the participant list, participant count, and required languages.

### 6.5 Audio chunk handler

When the backend receives `audio_chunk`, it:

1. Checks that the socket is registered.
2. Validates the room ID.
3. Reads the Base64-encoded audio.
4. Decodes it into raw WAV bytes.
5. Retrieves the room's required target languages.
6. Calls the shared pipeline once for that chunk.
7. Iterates over the generated language outputs.
8. Finds participants who requested each language.
9. Sends each recipient the relevant transcript, translated text, audio, and chunk metadata.

The sender's registered target language is included in the room's required-language list. Therefore, the sender can receive the translated result in their own selected target language as well.

The current handler uses `chunk_result` for the sender's own result and `translated_chunk` for other recipients' results.

### 6.6 Socket disconnection handler

When a participant disconnects, the backend removes their registration and updates room status.

This also affects future language discovery. If the only Hindi subscriber leaves, Hindi should no longer be included in the required-language list for subsequent chunks.

There is no reason for the current implementation to synthesize Hindi audio for future chunks when no registered participant in the room needs Hindi.

## 7. Translation pipeline — `pipeline.py`

This is the core audio-processing component. It contains the configuration, data structures, initialization logic, and three processing stages.

The pipeline is designed to process one audio chunk for multiple target languages rather than repeat transcription for each recipient.

## 7.1 Pipeline architecture

InputData

Audio bytes + required target languages

Stage 1

Acoustic processing — Whisper

Audio bytes → FFmpeg → WAV → transcript

Stage 2

Translation — OpenRouter

Transcript + target-language list → translations dictionary

Stage 3

Speech synthesis — Edge TTS

Translated text → one MP3 audio file per language

OutputData

Original transcript + translations + generated audio by language

### 7.2 Configuration — `Config`

The `Config` class holds the pipeline settings.

| Setting              | Purpose                                          |
| -------------------- | ------------------------------------------------ |
| `SAMPLE_RATE`        | Target sample rate of 16,000 Hz                  |
| `WHISPER_MODEL`      | Whisper model name, defaulting to `base`         |
| `OPENROUTER_API_KEY` | API credential read from the environment         |
| `OPENROUTER_MODEL`   | Translation model identifier                     |
| `OPENROUTER_URL`     | OpenRouter chat-completions endpoint             |
| Request timeout      | 120 seconds                                      |
| `LANGUAGES`          | Supported language codes and names               |
| `TTS_VOICES`         | Edge TTS voice mapped to each supported language |

The configured translation model is `nex-agi/nex-n2.5-pro`. The actual model availability and compatibility depend on the provider at runtime.

The voice configuration maps languages to voices, for example:

| Language  | Configured voice       |
| --------- | ---------------------- |
| English   | `en-US-AriaNeural`     |
| Telugu    | `te-IN-ShrutiNeural`   |
| Hindi     | `hi-IN-SwaraNeural`    |
| Tamil     | `ta-IN-PallaviNeural`  |
| Kannada   | `kn-IN-SapnaNeural`    |
| Malayalam | `ml-IN-SobhanaNeural`  |
| French    | `fr-FR-DeniseNeural`   |
| Spanish   | `es-ES-ElviraNeural`   |
| German    | `de-DE-KatjaNeural`    |
| Japanese  | `ja-JP-NanamiNeural`   |
| Chinese   | `zh-CN-XiaoxiaoNeural` |

### 7.3 Input and output data structures

The pipeline uses two dataclasses to keep input and output organized.

`InputData`

```
@dataclassclass InputData:    audio: bytes    target_languages: list[str] = field(        default_factory=lambda: ["te"]    )
```

`audio` contains the incoming audio bytes. `target_languages` contains the unique language codes required for the current chunk.

The default target language is Telugu if the caller does not provide a list. In the room-based workflow, the backend should explicitly pass the languages derived from the room.

`OutputData`

```
@dataclassclass OutputData:    transcript: str = ""    translations: dict[str, str] = field(        default_factory=dict    )    output_audio_by_language: dict[str, bytes] = field(        default_factory=dict    )
```

The output contains three logically distinct results:

- `transcript`: the recognized source speech.
- `translations`: translated text keyed by language code.
- `output_audio_by_language`: generated audio bytes keyed by language code.

For example, the output dictionaries might conceptually contain:

```
translations = {    "te": "Telugu translated text",    "hi": "Hindi translated text",    "ta": "Tamil translated text"}
```

The text here is illustrative, not a result from an actual pipeline run.

### 7.4 Initialization — `PreCompute`

The `PreCompute.run()` method prepares the dependencies needed by the model.

It checks the configuration, verifies that the OpenRouter API key is present, checks the required FFmpeg executable, initializes the Whisper model, and prepares an HTTP session for API calls.

The intended lifecycle is to initialize these shared resources when the application starts rather than initialize Whisper for every incoming audio chunk.

This reduces repeated setup overhead.

### 7.5 Stage 1: Acoustic processing

The `Model.acoustic_processing()` method converts the incoming audio into text.

Its flow is:

1. Receive the chunk's audio bytes.
2. Invoke FFmpeg using a subprocess.
3. Convert the audio to mono, 16 kHz, signed 16-bit PCM WAV.
4. Write the converted audio to a temporary WAV file.
5. Pass the file to `pywhispercpp`'s Whisper model.
6. Collect the returned segments.
7. Join the segment text into a single transcript.
8. Reject an empty transcript.

Conceptually:

```
Input audio bytes
       |
       v
     FFmpeg
       |
       v
Mono 16 kHz PCM WAV
       |
       v
Whisper transcription
       |
       v
Original transcript
```

Current limitation: the described implementation does not explicitly force Whisper to use English. If English is the expected source language, the configuration and model API should be checked to ensure that behavior. If participants may speak different source languages, the source-language handling needs to be defined explicitly.

### 7.6 Stage 2: Translation with OpenRouter

The `Model.translation()` method accepts:

- The original transcript.
- A list of target language codes.

It constructs a prompt instructing the translation model to return a JSON object mapping each requested language code to its translated text.

For example, the requested output shape is:

```
{
  "te": "Telugu translation",
  "hi": "Hindi translation",
  "ta": "Tamil translation"
}
```

The pipeline sends the request to the OpenRouter chat-completions endpoint using the configured model and authorization header.

The response is parsed as JSON. The implementation also attempts to handle JSON enclosed in Markdown code fences and checks that all requested language keys exist and contain nonempty text.

The reason for requesting one multilingual JSON response is efficiency: the application requests translations for the room's unique language set in one translation operation instead of making a separate translation request for each participant.

However, one API request does not guarantee a faster response in every situation. Translation latency depends on the model, prompt length, provider load, output size, and network latency. The model must also reliably follow the requested JSON format.

### 7.7 Stage 3: Speech synthesis with Edge TTS

The `Model.speech_synthesis()` method receives the translations dictionary and generates spoken audio for each language.

For each language, it:

1. Looks up the configured voice.
2. Creates an Edge TTS communication request.
3. Generates speech from the translated text.
4. Writes the resulting MP3 to a temporary file.
5. Reads the file into bytes.
6. Stores the bytes in `output_audio_by_language`.

For example:

```
Telugu translation → Telugu voice → Telugu MP3
Hindi translation  → Hindi voice  → Hindi MP3
Tamil translation  → Tamil voice  → Tamil MP3
```

This implementation generates one output audio file per target language for each processed chunk.

It does not generate a separate MP3 for every participant who speaks the same target language.

The configured Edge TTS voices are fixed by language; the current implementation does not clone the original speaker's voice.

### 7.8 Complete pipeline execution — `Model.run()`

The `Model.run()` method orchestrates the three stages.

The logical sequence is:

1. Validate the input audio and target languages.
2. Normalize and deduplicate language codes.
3. Verify that the requested languages are supported.
4. Transcribe the audio once.
5. Translate the transcript into the requested languages.
6. Synthesize speech for each language.
7. Return an `OutputData` object.

This means that a chunk requiring Telugu, Hindi, and Tamil follows one transcription stage, one multilingual translation call, and three language-specific synthesis operations.

The pipeline is sequential in its current design. The language-specific TTS operations are performed one after another unless the implementation is changed.

## 8. Complete end-to-end execution

Here is how the components work together during an actual session.

Other ParticipantsEdge TTSOpenRouterWhisperTranslation PipelineRoomManagerFlask-SocketIOParticipant A BrowserOther ParticipantsEdge TTSOpenRouterWhisperTranslation PipelineRoomManagerFlask-SocketIOParticipant A Browser#chatgpt-mermaid-\_r_3e0\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_3e0\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_3e0\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_3e0\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_3e0\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3e0\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_3e0\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_3e0\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_3e0\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_3e0\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_3e0\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_3e0\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_3e0\_ p{margin:0;}#chatgpt-mermaid-\_r_3e0\_ .actor{stroke:rgb(31, 78, 148);fill:rgb(9, 23, 44);stroke-width:1;}#chatgpt-mermaid-\_r_3e0\_ rect.actor.outer-path[data-look="neo"]{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ rect.note[data-look="neo"]{stroke:rgb(58, 132, 63);fill:rgb(48, 48, 48);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ text.actor>tspan{fill:rgb(237, 237, 237);stroke:none;}#chatgpt-mermaid-\_r_3e0\_ .actor-line{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ .innerArc{stroke-width:1.5;stroke-dasharray:none;}#chatgpt-mermaid-\_r_3e0\_ .messageLine0{stroke-width:1.5;stroke-dasharray:none;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ .messageLine1{stroke-width:1.5;stroke-dasharray:2,2;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ [id$="-arrowhead"] path{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ .sequenceNumber{fill:#505050;}#chatgpt-mermaid-\_r_3e0\_ [id$="-sequencenumber"]{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ [id$="-crosshead"] path{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3e0\_ .messageText{fill:rgb(237, 237, 237);stroke:none;}#chatgpt-mermaid-\_r_3e0\_ .labelBox{stroke:rgba(255, 255, 255, 0.15);fill:rgb(0, 0, 0);filter:none;}#chatgpt-mermaid-\_r_3e0\_ .labelText,#chatgpt-mermaid-\_r_3e0\_ .labelText>tspan{fill:rgb(237, 237, 237);stroke:none;}#chatgpt-mermaid-\_r_3e0\_ .loopText,#chatgpt-mermaid-\_r_3e0\_ .loopText>tspan{fill:rgb(237, 237, 237);stroke:none;}#chatgpt-mermaid-\_r_3e0\_ .sectionTitle,#chatgpt-mermaid-\_r_3e0\_ .sectionTitle>tspan{fill:rgb(237, 237, 237);stroke:none;}#chatgpt-mermaid-\_r_3e0\_ .loopLine{stroke-width:2px;stroke-dasharray:2,2;stroke:rgba(255, 255, 255, 0.15);fill:rgba(255, 255, 255, 0.15);}#chatgpt-mermaid-\_r_3e0\_ .note{stroke:rgb(58, 132, 63);fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_3e0\_ .noteText,#chatgpt-mermaid-\_r_3e0\_ .noteText>tspan{fill:rgb(237, 237, 237);stroke:none;font-weight:normal;}#chatgpt-mermaid-\_r_3e0\_ .activation0{fill:rgb(48, 48, 48);stroke:hsl(0, 0%, 8.8235294118%);}#chatgpt-mermaid-\_r_3e0\_ .activation1{fill:rgb(48, 48, 48);stroke:hsl(0, 0%, 8.8235294118%);}#chatgpt-mermaid-\_r_3e0\_ .activation2{fill:rgb(48, 48, 48);stroke:hsl(0, 0%, 8.8235294118%);}#chatgpt-mermaid-\_r_3e0\_ .actorPopupMenu{position:absolute;}#chatgpt-mermaid-\_r_3e0\_ .actorPopupMenuPanel{position:absolute;fill:rgb(9, 23, 44);box-shadow:0px 8px 16px 0px rgba(0,0,0,0.2);filter:drop-shadow(3px 5px 2px rgb(0 0 0 / 0.4));}#chatgpt-mermaid-\_r_3e0\_ .actor-man circle,#chatgpt-mermaid-\_r_3e0\_ line{fill:rgb(9, 23, 44);stroke-width:2px;}#chatgpt-mermaid-\_r_3e0\_ g rect.rect{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_3e0\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_3e0\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_3e0\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_3e0\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_3e0\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_3e0\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3e0\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Connect Socket.IOregister(name, target_language, room_id)Register participantregistration_resultroom_statusCapture microphone audioCreate 2-second WAV chunkaudio_chunk(audio_base64, timestamp, chunk_number)Get required room languagesUnique target languagesInputData(audio, target_languages)Convert and transcribe audioTranscriptTranslate into required languagesTranslations JSONGenerate audio per languageMP3 bytes per languageOutputDatachunk_result for A's languagetranslated_chunk for matching languagesDisplay transcript and play audioDisplay translation and play audio

### Worked example

Suppose the room contains these participants:

| Participant | Target language |
| ----------- | --------------- |
| A           | Telugu          |
| B           | Hindi           |
| C           | Tamil           |
| D           | Hindi           |

Participant A speaks a sentence in English.

Step 1 — Capture: Participant A's browser captures approximately two seconds of audio and emits an `audio_chunk` event.

Step 2 — Discover languages: the backend asks `RoomManager` for the unique target languages. The result is `["hi", "ta", "te"]`.

Step 3 — Transcribe: FFmpeg normalizes the audio, and Whisper generates one source transcript.

Step 4 — Translate: OpenRouter is asked to translate that transcript into Telugu, Hindi, and Tamil.

Step 5 — Synthesize: Edge TTS generates one MP3 for each of those languages.

Step 6 — Route: the backend sends the Telugu result to A, the Hindi result to B and D, and the Tamil result to C.

Step 7 — Render: each browser displays the transcript and its own translated text and audio. The frontend orders the cards by the capture timestamp and chunk number.

The important optimization is that participants B and D share the same Hindi output for this chunk. The application does not need to translate and synthesize the same Hindi text twice.

## 9. How the current system handles latency

The current pipeline has several sequential operations:

| Stage         | Work performed                 | Main latency contributors                      |
| ------------- | ------------------------------ | ---------------------------------------------- |
| Capture       | Collect a chunk of audio       | Chunk duration and buffering                   |
| Upload        | Send audio to the backend      | Network and payload size                       |
| Preprocessing | Convert audio using FFmpeg     | Conversion and temporary-file I/O              |
| ASR           | Transcribe with Whisper        | Model size and CPU resources                   |
| Translation   | Call OpenRouter                | Network, model inference, output generation    |
| TTS           | Generate each language's audio | Provider response time and number of languages |
| Delivery      | Encode and send outputs        | Base64 overhead, payload size, client network  |
| Playback      | Decode and play MP3            | Browser scheduling and audio duration          |

The current capture interval is approximately two seconds. That does not mean the translation is guaranteed to finish within two seconds. A chunk is only ready for delivery after the processing stages complete.

The main architectural choices currently affecting performance are:

- Whisper is shared: the model is initialized once.
- Processing is locked: only one model pipeline invocation can execute through the shared processing lock at a time.
- Translation is grouped by language: one translation request covers the room's unique language list.
- TTS is per language: additional target languages add synthesis work.
- Output audio is transmitted in Base64: this increases payload size compared with transmitting raw binary audio.

These are the current design trade-offs. Actual latency needs to be measured using timestamps around each stage rather than inferred from total request time.

## 10. Current error handling and technical considerations

### Socket.IO client loading issue

The most recent browser error was:

```
GET /socket.io/socket.io.js 400 (BAD REQUEST)
Uncaught ReferenceError: io is not defined
```

The second error happens because the Socket.IO client library did not load. The current troubleshooting step is to load a compatible Socket.IO JavaScript client before the main frontend script.

For example, the CDN script should appear before any code that calls `io()`:

```
<script src="https://cdn.socket.io/4.8.1/socket.io.min.js"></script>
```

The browser client version must be compatible with the Python Socket.IO and Engine.IO versions used by Flask-SocketIO. A CDN script is a client-library loading change; it does not change the translation pipeline.

### Other considerations in the current implementation

- The incoming Socket.IO payload size must remain within the configured limit.
- API failures and malformed translation JSON need to be reported clearly.
- An empty transcript should not continue to translation and TTS.
- The current exception handling should distinguish malformed Base64 from errors originating in Whisper, OpenRouter, or Edge TTS.
- The shared model lock is safe for the current simple design but limits throughput.
- If all participants disconnect or a target language is no longer needed, the backend should use the current registration state when selecting languages for the next chunk.
- A disconnect during processing may make the recipient list stale unless recipients are checked again before delivery.

## 11. What is implemented versus what remains incomplete

It is important to distinguish the architecture and code we have established from capabilities that have not yet been verified through end-to-end testing.

### Implemented in the current design

- HTML/CSS/JavaScript registration and responsive two-column layout.
- Browser microphone capture and approximately two-second WAV chunks.
- Capture timestamps and chunk numbers for chronological rendering.
- Flask and Flask-SocketIO application structure.
- Room participant tracking and unique target-language discovery.
- Whisper transcription, OpenRouter translation, and Edge TTS synthesis stages.
- Language-based delivery of translated text and MP3 audio.
- Single-language HTTP upload path.

### Not yet established as complete

- Verified live end-to-end operation after resolving the current Socket.IO client loading error.
- Measured latency and throughput for each pipeline stage.
- Multi-room isolation beyond `main_room`.
- Persistent participant profiles or conversation history.
- Overlap reconciliation, context-preserving transcript correction, and duplicate-speech handling across chunks.
- Voice cloning or original-speaker voice mimicry.
- Production-grade job queues, horizontal scaling, authentication, and operational monitoring.

The current implementation should therefore be treated as the initial room-based multilingual audio translation system, not as a completed production conferencing platform.

## 12. Security and configuration

The OpenRouter API key must be stored in an environment variable and never exposed in `index.html`, JavaScript, browser logs, or source control.

For example, the backend can read:

```
OPENROUTER_API_KEY=your_api_key
OPENROUTER_MODEL=nex-agi/nex-n2.5-pro
WHISPER_MODEL=base
```

These values belong in the backend environment, not in the HTML. If a real API key was previously hardcoded or committed, revoke it and create a replacement.

For deployment, the application will also need appropriate origin restrictions, secret management, authentication, resource limits, and error logging.

## 13. The central design decisions

The current project has five important architectural decisions:

1. The browser sends audio, not a target language for every chunk. Language preferences are stored at registration time.
2. The room determines which languages are needed. The backend discovers the unique language set from current participants.
3. Transcription happens once per audio chunk. Whisper does not need to run once per target language.
4. Translations and speech are generated per language. Recipients with the same target language share the same output.
5. The frontend orders messages by capture time. It does not rely on the order in which asynchronous processing completes.

Together, these decisions establish the core end-to-end flow:

Microphone capture → audio chunk → Flask-SocketIO → room language discovery → Whisper transcription → OpenRouter translation → Edge TTS synthesis → language-based delivery → translated text and audio playback.

That is the current system's complete logical architecture. The immediate next step is to resolve the Socket.IO client-loading problem, then verify one participant first and multiple participants with different target languages before making further pipeline changes.