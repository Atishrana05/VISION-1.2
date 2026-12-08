# ADRAXO – Voice Assistant with a Holographic Interface

ADRAXO is a Python desktop voice assistant for Windows. It opens its animated holographic interface and starts listening immediately. Speak in English, Hindi or Hinglish.

## Features

- Starts listening immediately after launch (no double-clap required)
- Say "Hey ADRAXO" after putting the assistant to sleep
- Animated holographic interface with mouse controls and optional hand tracking
- Voice commands for opening Chrome/YouTube, web search, music search, screenshots, photos, folders, volume and battery
- Local memory for your name, notes and recent conversations
- Local AI chat through [Ollama](https://ollama.com)
- Neural voice through edge-tts, with pyttsx3 as an offline Windows fallback

## Windows setup

Requirements: Windows 10/11, Python 3.10 or 3.11 (64-bit), microphone, and [Ollama for Windows](https://ollama.com/download).

Open this folder in VS Code and run:

\`\`\`powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install --upgrade pip
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
\`\`\`

Activation is optional. Calling the virtual-environment Python directly avoids PowerShell execution-policy problems.

Install the local AI model:

\`\`\`powershell
ollama pull llama3.2:1b
\`\`\`

Run ADRAXO:

\`\`\`powershell
.\\.venv\\Scripts\\python.exe Adraxo.py
\`\`\`

ADRAXO should open its interface, greet you and begin listening. Speech recognition and neural voice need an internet connection; Ollama must be running for local AI answers.

## Windows audio permissions

In Settings → System → Sound → Input, select the built-in Microphone Array and set a suitable input volume. Also allow microphone and camera access for desktop apps under Settings → Privacy & security.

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
