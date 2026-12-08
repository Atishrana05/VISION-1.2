# ADRAXO – Voice Assistant with a Holographic Interface

ADRAXO is a Python desktop voice assistant for Windows. It opens its animated holographic interface and starts listening immediately. Speak in English, Hindi or Hinglish.

## Features

- Starts listening immediately after launch (no double-clap required)
- Say "Hey ADRAXO" after putting the assistant to sleep
- Animated holographic interface with mouse controls and optional hand tracking
- Voice commands for opening Chrome/YouTube, web search, music search, screenshots, photos, folders, volume and battery
- Local memory for your name, notes and recent conversations
- Local AI chat and conversational context through [Ollama](https://ollama.com)
- Voice task planning for short multi-step desktop workflows
- Safe desktop actions: launch approved apps, open URLs, web search, create Desktop folders, screenshots, volume, battery and system status
- Optional keyboard shortcuts and confirmed text typing in the currently focused app
- Friendly, concise responses with occasional relevant suggestions
- Confirmation before typing into another app, clearing saved memory, or closing ADRAXO
- Neural voice through edge-tts, with pyttsx3 as an offline Windows fallback
- Offline speech recognition through Vosk when a local model is available; online recognition is used as a fallback

## Windows setup

Requirements: Windows 10/11, Python 3.10 or 3.11 (64-bit), microphone, and [Ollama for Windows](https://ollama.com/download).

Open this folder in VS Code and run:

\`\`\`powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
\`\`\`

Activation is optional. Calling the virtual-environment Python directly avoids PowerShell execution-policy problems.

Install the local AI model:

\`\`\`powershell
ollama pull llama3.2:1b
\`\`\`

Run ADRAXO:

\`\`\`powershell
.\.venv\Scripts\python.exe Adraxo.py
\`\`\`

ADRAXO should open its interface, greet you and begin listening. Vosk speech recognition works offline when its model folder is present. ADRAXO checks `models/vosk-model-small-en-us-0.15` inside this project and `C:\\ADRAXO_AI_Phase1\\models\\vosk-model-small-en-us-0.15`. You can also set `ADRAXO_VOSK_MODEL` to another model folder. If no local model is found, speech recognition falls back to Google's online service. Neural voice through edge-tts needs internet; pyttsx3 is the offline fallback. Ollama must be running for local AI answers.

## Windows audio permissions

In Settings → System → Sound → Input, select the built-in Microphone Array and set a suitable input volume. Also allow microphone and camera access for desktop apps under Settings → Privacy & security.

## Voice task control and safety

Unrecognized voice requests are sent to the local Ollama model as a constrained JSON task plan. ADRAXO only executes its allowlisted actions; it does not run arbitrary shell commands or generated code. Multi-step requests joined with words such as "and", "then", "aur" or "phir" are sent to the task planner.

Examples:
- "Open Chrome and search for Python tutorials"
- "Create a folder named BGMI on my Desktop"
- "Take a screenshot"
- "Set volume to 30"
- "Tell me my battery and system status"
- "Type this into the active window: hello there" (ADRAXO asks for voice confirmation first)
- "Remember that I prefer short answers"

Destructive operations, purchases, payments, sending messages, deleting files, arbitrary terminal commands and system shutdown are not part of the automatic action set. Review the active window before confirming text typing or keyboard shortcuts. The task planner uses the local model, so the Ollama service and configured model must be running.

## Interface controls

- Mouse drag: rotate the hologram
- Scroll or + / -: zoom
- R: reset
- F: fullscreen
- Q or Esc: close the interface

Hand tracking is optional. If the camera or MediaPipe is unavailable, mouse controls still work.

## Local files

Memory, screenshots and photos are stored on this computer.

## License

MIT – see LICENSE.

## Automatic startup and hand gestures

1. Install dependencies in the project environment as shown above.
2. In PowerShell, run: `powershell -ExecutionPolicy Bypass -File .\\install_autostart.ps1`
3. ADRAXO will launch when you sign in to Windows. This is a one-time setup; it does not run before Windows login.
4. Gesture control starts automatically when a webcam is available. Keep the camera unobstructed and allow camera access for desktop apps.

Default gestures:
- Point with the index finger (ring finger folded) to move the pointer.
- Pinch thumb and index finger once to click.
- Raise index and middle fingers and move your hand vertically to scroll.
- The interface shows a live hand-camera preview and tracker status to help diagnose gesture issues.

To disable gesture control for a session, set `$env:ADRAXO_GESTURES="0"` before launching ADRAXO.
To remove auto-start, run: `powershell -ExecutionPolicy Bypass -File .\\uninstall_autostart.ps1`.

Gesture control is optional. If no webcam or compatible MediaPipe installation is available, ADRAXO continues in voice mode. Review actions on screen before allowing clicks; do not use gestures for sensitive transactions.
