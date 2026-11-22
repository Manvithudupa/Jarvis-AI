# JARVIS Desktop Assistant

A CPU-only Windows desktop assistant with a Mark-style PyQt6 HUD. It uses a
strict tool protocol: when cloud AI is configured, the model may only return a
validated JSON request for an action the app has already registered. The AI
never supplies shell commands, executable paths, or code.

**No Ollama. No local large language model. No CUDA. No dedicated GPU.**

## Features

- Typed commands and MIC voice input with automatic silence stop
- Local, opt-in **“Hey Jarvis”** wake word with hands-free commands
- Optional Gemini cloud reasoning through Google AI Studio
- Safe application launching and website/search/YouTube opening
- Gmail unread/recent reading, draft listing/creation, and confirmed draft
  sending/deletion
- Free RSS news via Google News or another RSS feed
- Keyless weather via Open-Meteo
- Screenshots, master volume, mute, timers, and battery/system telemetry
- Local Windows speech output with a speaker toggle
- Confirmation dialog before a draft is created or sent
- A responsive HUD with a single background worker

The application starts without an AI key. Deterministic commands continue to
work offline; cloud AI is optional.

## Architecture

```text
User text or voice
        |
        v
Assistant service  ->  one Qt worker thread
        |
        v
Intent router  ->  Gemini (strict JSON) or local deterministic fallback
        |
        v
Pydantic validation  ->  server-side confirmation policy
        |
        v
Static tool allowlist / registry  ->  one approved tool
        |
        v
Short reply  ->  HUD transcript + optional text-to-speech
```

Important boundaries:

- The UI contains no Gmail, AI, browser, or application-launch business logic.
- The worker owns assistant calls, microphone recording, transcription,
  metrics, and timers. TTS has its own audio thread.
- The AI response is accepted only as a single JSON object with a known
  intent and valid arguments. Malformed output executes nothing.
- Arbitrary email sending, file deletion, power control, screenshot upload,
  arbitrary URLs with non-HTTP schemes, shell execution, arbitrary paths, and
  dynamic code execution are not registered actions.

## Project Layout

```text
Jarvis-AI/
├── main.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── app/
│   ├── __init__.py
│   ├── service.py
│   ├── models.py
│   ├── router.py
│   ├── confirmations.py
│   ├── state.py
│   └── history.py
├── ai/
│   ├── __init__.py
│   ├── base.py
│   ├── gemini_client.py
│   └── mock_client.py
├── tools/
│   ├── __init__.py
│   ├── registry.py
│   ├── browser.py
│   ├── applications.py
│   ├── gmail.py
│   ├── news.py
│   ├── system.py
│   └── timers.py
├── voice/
│   ├── __init__.py
│   ├── microphone.py
│   ├── speech_to_text.py
│   ├── text_to_speech.py
│   └── wake_word.py
├── ui/
│   ├── __init__.py
│   ├── main_window.py
│   ├── hud_widget.py
│   ├── worker.py
│   ├── styles.py
│   └── widgets.py
└── tests/
    ├── __init__.py
    ├── test_router.py
    ├── test_tools.py
    ├── test_confirmations.py
    ├── test_gmail.py
    ├── test_news.py
    ├── test_voice_state.py
    └── test_service.py
```

## Requirements

- Windows 10 or 11
- Python 3.11 or newer
- A working microphone for voice commands (typed commands work without one)
- Internet for Gemini, Gmail, RSS news, or weather
- No GPU or local LLM runtime

`pycaw` is installed only on Windows. Screenshot, volume, and application
launching are Windows-oriented features.

## Setup

### 1. Create a virtual environment

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Create the local configuration

```powershell
Copy-Item .env.example .env
notepad .env
```

Never commit `.env`. It is already listed in `.gitignore`.

### 3. Configure `.env`

| Key | Purpose |
| --- | --- |
| `AI_PROVIDER` | `gemini` is the only provider currently implemented. |
| `AI_MODEL` | Exact Gemini model ID available to your API key. Empty disables cloud AI. |
| `GEMINI_API_KEY` | Google AI Studio API key. Empty disables cloud AI. |
| `USER_NAME` | Name used in assistant prompts and replies. |
| `ASSISTANT_NAME` | Name shown in the HUD and used by the prompt. |
| `STT_MODEL` | Local `faster-whisper` model. Defaults to `base.en`; `tiny` is faster but much less accurate. |
| `STT_LANGUAGE` | Recognition language, such as `en`. |
| `NEWS_RSS_URL` | HTTP(S) RSS feed used for headlines. |
| `WEATHER_LOCATION` | Optional default city for keyless weather. |

The app needs both `GEMINI_API_KEY` and `AI_MODEL` to enable the cloud brain.
Leaving either empty is a supported offline mode.

### 4. Gemini API key (optional)

1. Open [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Create an API key for your Google account.
3. Put the key in `GEMINI_API_KEY` in `.env`.
4. Set `AI_MODEL` to the exact model ID available in AI Studio for that key.
   Do not guess a model name; use the identifier shown in your account.
5. Restart the app. The HUD should show `AI LINK` instead of `AI OFFLINE`.

The key stays in the environment/local `.env`; it is never hard-coded in the
source. The Gemini client uses a 20-second timeout and one retry for transient
or rate-limit failures. If the cloud request fails, supported deterministic
commands can still fall back to the local router.

### 5. Gmail OAuth (optional)

Gmail can read messages, list existing drafts, create drafts, and send or
permanently delete a draft after confirmation. The app requests exactly these
scopes:

```text
https://www.googleapis.com/auth/gmail.readonly
https://www.googleapis.com/auth/gmail.compose
```

Google's `gmail.compose` scope covers listing, reading, creating, sending,
and deleting drafts, so the broader `gmail.send` scope is not requested.
Sending and deletion always require the in-app confirmation dialog and show
the actual recipient, subject, and body preview. JARVIS cannot compose and
send a new message in one step.

1. Open the [Google Cloud Console](https://console.cloud.google.com/).
2. Create or select a project.
3. Go to **APIs & Services -> Library**, search for **Gmail API**, and enable it.
4. Configure the **OAuth consent screen**:
   - Choose **External** for a personal Google account.
   - Add your own Google account as a **test user** while the app is in
     testing mode.
   - The app requests its two scopes at authorization time.
5. Go to **APIs & Services -> Credentials -> Create credentials ->
   OAuth client ID**.
6. Choose **Desktop app** as the application type, create it, and download
   the JSON file.
7. Rename the downloaded file to `credentials.json` and place it in this
   project's root folder (next to `main.py`).
8. Start the app and ask, for example, `read my unread emails`. On first use,
   a browser window opens for Google sign-in and consent. The resulting
   `token.json` is stored in the project root and gitignored.

If you use an OAuth consent screen in **Testing** mode, Google may expire the
refresh token after seven days. If Gmail stops authorizing, delete
`token.json`, restart the app, and complete the browser flow again.

Never share or commit `credentials.json` or `token.json`.

### 6. Run

```powershell
python main.py
```

The HUD should open in `READY`. Select **MIC** and speak; recording stops after
1.2 seconds of silence (12-second maximum), or select **STOP LISTENING** to
finish early. You can also type a command and press Enter.

On the first voice request, `faster-whisper` downloads the configured CPU
model into `.cache/whisper/` (about 145 MB for the default `base.en`). The first
wake-word activation downloads the small local openWakeWord model into
`.cache/openwakeword/`. Speech audio never leaves the machine; only the
resulting command text is sent to Gemini when cloud AI is enabled.

## Commands

Commands are routed through the AI when configured, then through conservative
local parsing when the cloud is unavailable.

For hands-free use, enable **HEY JARVIS** in the top bar and say “Hey Jarvis”
while the assistant is idle. Wait for the microphone indicator, then speak the
command. Both MIC and wake-word captures stop automatically after 1.2 seconds
of silence (12-second maximum). If no speech is detected, they stop after 6
seconds.

| Example | Action |
| --- | --- |
| `Open Chrome` | Launch an installed application by alias |
| `Open VS Code` | Launch an installed application by alias |
| `Open Calculator` | Launch an installed application by alias |
| `Open Gmail` | Open Gmail in the default browser |
| `Open GitHub` | Open GitHub in the default browser |
| `Open example.com` | Open a website with an HTTP(S) URL |
| `Search for laptop reviews in Chrome` | Google search in the requested browser |
| `Play relaxing music on YouTube` | Open YouTube search results |
| `Read my unread emails` | List a few unread Gmail messages |
| `Read my latest email` | Read a short excerpt of the newest email |
| `Create a draft email to alex@example.com saying I will join at 4 PM` | Show a confirmation dialog, then create a draft |
| `List my Gmail drafts` | Show up to ten drafts with their recipient and subject |
| `Send draft 2` | Preview that existing draft, then send it after confirmation |
| `Send the draft` | Send the latest draft JARVIS created this session, or the newest existing draft |
| `Delete draft 2` | Preview that existing draft, then permanently delete it after confirmation |
| `Delete the draft` | Permanently delete the latest session draft, or the newest existing draft |
| `What is the weather in Bengaluru?` | Keyless Open-Meteo current weather |
| `Get the latest news` | Fetch and cache RSS headlines |
| `Set a timer for ten minutes` | In-memory timer, 10 seconds to 24 hours |
| `List timers` / `Cancel timer` | Inspect or cancel active timers |
| `Take a screenshot` | Save a PNG under `screenshots/` |
| `Set volume to 40` / `Mute` / `Unmute` | Change Windows master audio |
| `What is my battery percentage?` | Battery, CPU, RAM, disk report |
| `Stop speaking` | Stop TTS immediately; never needs the AI |

Gmail draft creation requires the cloud AI to be configured, because the
deterministic local parser does not compose message bodies. Gmail reads,
draft listing, sending and deleting existing drafts by number, and every
other feature in the table work without cloud AI.

Supported application aliases include Chrome, Edge, Firefox, Brave, VS Code,
Notepad, Calculator, File Explorer, Command Prompt, PowerShell, Discord, and
Spotify. The assistant can **open** a terminal application by alias, but it
never runs commands inside it.

Open websites and browser searches require only HTTP(S). Application launching
accepts aliases from a fixed local allowlist, never a path supplied by the AI.
If a program is missing, add a fixed alias in `tools/applications.py`.

## Offline and Cloud Behavior

- Leave `GEMINI_API_KEY` and/or `AI_MODEL` empty to run without cloud AI.
- The deterministic router still handles screenshots, system status, news,
  weather, timers, volume, Gmail reads, Gmail draft listing, sending, and
  deletion, website/app launches, searches, and YouTube for the supported
  phrasings.
- Free-form chat and some conversational phrasing need the cloud AI.
- Timers are in-memory and are not persisted across restarts.
- News is cached for ten minutes. Weather is fetched only when requested.
- The app does not make a Gemini call at startup or for HUD telemetry.

## Security and Privacy

- **No arbitrary execution.** The AI cannot submit Python, PowerShell, shell
  commands, executable paths, or arbitrary browser commands. Only registered
  intents run, and every argument set is re-validated immediately before the
  tool runs.
- **No arbitrary email sending.** JARVIS can send only a Gmail draft selected
  from the user's drafts, and only after a confirmation dialog showing its
  actual recipient, subject, and body. The Gmail scopes are read-only +
  compose; no separate send scope is requested.
- **No arbitrary draft deletion.** JARVIS can delete only a Gmail draft shown
  in the confirmation preview, and only after explicit approval. Deleting a
  draft is permanent and is not moved to Trash.
- **Server-side confirmation.** Draft creation shows To, Subject, and Body with
  **Create Draft** and **Cancel**. Sending shows the resolved recipient,
  subject, and body with **Send Email** and **Cancel**, and cannot be undone.
  Deletion shows the same fields with **Delete Draft** and **Cancel** and
  permanently removes the Gmail draft. The confirmation freezes the exact
  draft id, so the selected draft cannot change after review. The AI's
  `requires_confirmation` value is advisory; the application policy is
  authoritative.
- **No private email in cloud history.** Email bodies and news contents are
  kept local; the service substitutes a safe summary for the rolling AI
  history.
- **Secret handling.** API keys and OAuth tokens live in local files and are
  excluded by `.gitignore`. Logs pass through redaction, and tools log
  exception types only, not private payloads. Token file permissions are set
  to owner-only where the platform permits it.
- **Local screenshots.** Screenshots are written to `screenshots/`, which is
  gitignored. The app never uploads them.
- **Local speech.** TTS uses the Windows speech engine. The HUD speaker toggle
  stops playback and can disable speech entirely.
- **One microphone capture.** A process-wide lock and a single worker prevent
  two listeners from recording at once. Wake-word listening is off by default,
  pauses during commands and spoken replies, and only processes audio locally.
- **Network endpoints.** Gemini (when configured), Google Gmail APIs (when
  configured), the RSS URL, and Open-Meteo weather. There is no telemetry.

Be careful what you type: user commands are sent to Gemini when cloud AI is
enabled. Do not paste passwords, API keys, OAuth tokens, or other secrets into
the chat.

## Tests

The automated suite does not need a real microphone, Gmail account, Gemini
key, browser, or internet connection. External services and hardware are
mocked.

```powershell
python -m pytest -q
python -m compileall -q main.py config.py app ai tools voice ui tests
```

The offline suite covers the voice state machine, wake-word handoff, speech
model settings, and VAD stop logic. Automated tests mock live integrations;
after configuring keys, manually verify your own Gemini, Gmail, browser,
microphone, and speech setup.

## Troubleshooting

**HUD says `AI OFFLINE`.** Set both `GEMINI_API_KEY` and `AI_MODEL` in `.env`
and restart. A key configured without a model is intentionally offline.

**Gmail says setup is needed.** Confirm `credentials.json` is in the project
root, not a subfolder, and that the Gmail API is enabled for that Cloud project.

**Gmail authorization fails or expires.** Delete `token.json`, restart, and
repeat the browser flow. In testing mode, expect a seven-day refresh-token
limit. Make sure your Google account is listed as a test user.

**No microphone input.** Check Windows microphone privacy settings and the
default input device. Typed commands work without a microphone. MIC and
wake-word captures stop after 1.2 seconds of silence, after 6 seconds without
speech, or at the 12-second limit.

**“Hey Jarvis” is not triggering.** Tick **HEY JARVIS** in the top bar and make
sure the status reads `HEY JARVIS` or `WAKE STANDBY`. Say the phrase at a normal
pace. Wake listening pauses while JARVIS is speaking or working. If it still
fails, check `logs/jarvis.log` for a wake-word error.

**The first transcription is slow.** The first voice request may download the
Whisper model and initialize the CPU model. Later requests reuse it.

**No speech output.** Check Windows output volume and the HUD speaker toggle.
Try a different installed Windows voice if the local engine has no voice data.

**An application is not found.** Only the fixed aliases and locally discovered
install locations are supported. Add a known executable and aliases to
`tools/applications.py`; do not pass arbitrary paths through chat.

**News or weather fails.** These features need internet access. News can fall
back to its short cache; weather has no offline data.

Runtime logs are written to `logs/jarvis.log` with rotation. They are
gitignored and redacted. Screenshots use `screenshots/`; local speech models use
`.cache/whisper/` and `.cache/openwakeword/`.

## Current Limitations

- Windows is the target platform for application launching, volume, and
  screenshot behavior.
- Gmail can list, send, and delete existing drafts, and create new ones.
  Draft results are limited to the ten most recent drafts. Attachments in an
  existing draft are sent as-is but are not shown in the confirmation preview.
  Deleting a draft is permanent. Labels and account switching are not
  implemented.
- Wake word is limited to the local “Hey Jarvis” model and is off by default.
  It is unavailable while a command is processing or a reply is playing.
- Timers and conversation history are in-memory and reset when the app closes.
- Closing during an in-flight cloud request displays a shutting-down state
  while the worker finishes or times out; the network call is not forcibly
  cancelled.
- Cloud AI, Gmail, RSS, weather, browser launching, microphone capture, and
  audible TTS require live verification with your own environment.
