import asyncio
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime

try:
    import pygame
    HAS_PYGAME = True
except Exception:
    HAS_PYGAME = False

try:
    import pyttsx3
    HAS_PYTTSX3 = True
except Exception:
    HAS_PYTTSX3 = False

try:
    import psutil
except Exception:
    psutil = None

import cv2
import ollama
import pyaudio
import speech_recognition as sr

try:
    import edge_tts          # natural neural voices (needs internet)
    HAS_EDGE = True
except Exception:
    HAS_EDGE = False

try:
    from vosk import Model as VoskModel, KaldiRecognizer
    HAS_VOSK = True
except Exception:
    VoskModel = KaldiRecognizer = None
    HAS_VOSK = False


# ==================== CONFIG ==================== #
ASSISTANT_NAME = "ADRAXO"
CREATOR_NAME = "Atish Rana"                 # change to your name
OLLAMA_MODEL = "llama3.2:1b"               # any model you have pulled with `ollama pull`
MEMORY_FILE = "memory.json"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(tempfile.gettempdir(), "adraxo_state.txt")   # interface.py reads this
INTERFACE_PATH = os.path.join(SCRIPT_DIR, "interface.py")
INTERFACE_ARGS = []                   # e.g. ["--hd"] for Full HD, ["--sd"] for lighter/faster

# ---- Voice ----
TTS_ENGINE = "edge"                   # "edge" = natural neural voice (recommended) | "macos" = built-in `say`
EDGE_VOICE = "en-IN-PrabhatNeural"  # others: en-US-GuyNeural, en-GB-RyanNeural, en-US-AndrewNeural
EDGE_RATE = "-12%"
EDGE_PITCH = "-18Hz"
EDGE_VOLUME = "+50%"
PLAY_VOLUME = 1.0                     # playback volume
ULTRON_EFFECT = False                 # optional macOS effect disabled by default
ULTRON_FX = ["compand", "0.02,0.2", "6:-70,-60,-20", "-5", "-90", "0.1",
             "pitch", "-80",
             "chorus", "0.7", "0.9", "55", "0.4", "0.25", "2", "-t",
             "equalizer", "2800", "1.0q", "+3",
             "bass", "+3",
             "pad", "0", "0.5",
             "reverb", "20", "50", "60",
             "norm", "-0.5"]
SOX_PATH = shutil.which("sox")
VOICE_CANDIDATES = []
VOICE_RATE = 150

# ---- Double clap ----
CLAP_THRESHOLD = 180
CLAP_MIN_INTERVAL = 0.1
CLAP_MAX_INTERVAL = 0.8
CLAP_DEBOUNCE = 0.05
AUDIO_CHUNK = 1024
AUDIO_RATE = 44100
AUDIO_FORMAT = pyaudio.paInt16
AUDIO_CHANNELS = 1

# ---- Listening ----
WAKE_LISTEN_TIMEOUT = 4
WAKE_PHRASE_TIME = 3
COMMAND_LISTEN_TIMEOUT = 4
COMMAND_PHRASE_TIME = 8
MAX_AUDIO_FAILURES = 3
CALIBRATION_INTERVAL = 120
WAKE_PHRASES = ["hey adraxo", "hey adrax", "a draxo", "adraxo"]

# ==================== STATE ==================== #
conversation_mode = False
initial_clap_activation_done = False
clap_trigger_event = threading.Event()
audio_lock = threading.Lock()
audio_failure_count = 0
last_calibration_time = 0
interface_proc = None


def pick_voice():
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5).stdout
        for name in VOICE_CANDIDATES:
            if re.search(rf"^{re.escape(name)}\s", out, re.MULTILINE):
                return name
    except Exception:
        pass
    return None


VOICE = pick_voice()


def set_speaking(flag):
    """Tell the interface whether ADRAXO is speaking (interface turns red)."""
    try:
        with open(STATE_FILE, "w") as f:
            f.write("speaking" if flag else "idle")
    except Exception:
        pass


set_speaking(False)

# ==================== SPEECH RECOGNIZER ==================== #
def create_recognizer():
    r = sr.Recognizer()
    r.pause_threshold = 0.6
    r.phrase_threshold = 0.2
    r.non_speaking_duration = 0.3
    r.energy_threshold = 150
    r.dynamic_energy_threshold = True
    return r


recognizer = create_recognizer()


def calibrate_microphone_once(force=False):
    global last_calibration_time
    now = time.time()
    if not force and last_calibration_time and (now - last_calibration_time) < CALIBRATION_INTERVAL:
        return
    try:
        print("Calibrating microphone for ambient noise...")
        with audio_lock:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.8)
        recognizer.energy_threshold = max(80, min(250, recognizer.energy_threshold))
        last_calibration_time = time.time()
        print(f"Microphone calibrated (energy threshold {int(recognizer.energy_threshold)})")
    except Exception as e:
        print(f"Microphone calibration warning: {e}")


def reset_audio_pipeline(reason="audio recovery"):
    global recognizer, audio_failure_count
    print(f"[Audio] Resetting recognizer: {reason}")
    recognizer = create_recognizer()
    audio_failure_count = 0


def note_audio_failure(reason):
    global audio_failure_count
    audio_failure_count += 1
    print(f"[Audio] warning ({audio_failure_count}/{MAX_AUDIO_FAILURES}): {reason}")
    if audio_failure_count >= MAX_AUDIO_FAILURES:
        reset_audio_pipeline(reason)


_vosk_model = None
_vosk_model_checked = False


def offline_transcribe(audio):
    """Use a local Vosk model when available; this does not require internet."""
    global _vosk_model, _vosk_model_checked
    if not HAS_VOSK:
        return ""
    if _vosk_model is None and not _vosk_model_checked:
        _vosk_model_checked = True
        candidates = [
            os.environ.get("ADRAXO_VOSK_MODEL", ""),
            os.path.join(SCRIPT_DIR, "models", "vosk-model-small-en-us-0.15"),
            os.path.join(os.environ.get("SystemDrive", "C:"), "ADRAXO_AI_Phase1", "models",
                         "vosk-model-small-en-us-0.15"),
            os.path.join(os.path.expanduser("~"), "ADRAXO_AI_Phase1", "models",
                         "vosk-model-small-en-us-0.15"),
        ]
        model_path = next((p for p in candidates if p and os.path.isdir(p)), None)
        if model_path:
            try:
                print(f"[Speech] Loading offline model: {model_path}")
                _vosk_model = VoskModel(model_path)
            except Exception as e:
                print("[Speech] Vosk model load failed:", repr(e))
        else:
            print("[Speech] Offline Vosk model not found; Google recognition needs internet.")
    if _vosk_model is None:
        return ""
    try:
        raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
        decoder = KaldiRecognizer(_vosk_model, 16000)
        decoder.AcceptWaveform(raw)
        return json.loads(decoder.FinalResult()).get("text", "").strip()
    except Exception as e:
        print("[Speech] Offline recognition failed:", repr(e))
        return ""


def safe_listen(timeout=5, phrase_time=6, mode="command"):
    """Listen once; prefer local Vosk, then fall back to Google's online recognizer."""
    try:
        with audio_lock:
            with sr.Microphone() as source:
                print(f"Listening ({mode})...")
                audio = recognizer.listen(source, timeout=max(1, int(timeout)),
                                          phrase_time_limit=max(1, int(phrase_time)))
        text = offline_transcribe(audio)
        if not text:
            try:
                text = recognizer.recognize_google(audio, language="en-IN").strip()
            except sr.RequestError as e:
                print(f"[Speech] Online recognition unavailable: {e}")
                text = ""
            except sr.UnknownValueError:
                text = ""
        if text:
            global audio_failure_count
            audio_failure_count = 0
            print(f"Heard ({mode}): {text}")
        return text
    except sr.WaitTimeoutError:
        return ""
    except sr.UnknownValueError:
        note_audio_failure("speech was not understood")
    except sr.RequestError as e:
        note_audio_failure(f"recognition service error: {e}")
    except OSError as e:
        note_audio_failure(f"microphone error: {e}")
    except Exception as e:
        note_audio_failure(f"unexpected listen error: {e}")
    return ""


def listen_for_command(timeout=COMMAND_LISTEN_TIMEOUT, phrase_time=COMMAND_PHRASE_TIME):
    return safe_listen(timeout, phrase_time, "command")


def listen_for_wake_word():
    return safe_listen(WAKE_LISTEN_TIMEOUT, WAKE_PHRASE_TIME, "wake")


# ==================== MEMORY ==================== #
def load_memory():
    default = {"name": "", "notes": [], "last_conversation": []}
    try:
        if not os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(default, f, indent=4)
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            memory = json.load(f)
        for key, val in default.items():
            memory.setdefault(key, val)
        return memory
    except Exception as e:
        print("Memory load error:", e)
        return default


def save_memory(memory):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(memory, f, indent=4)
    except Exception as e:
        print("Memory save error:", e)


def save_conversation(user_text, assistant_reply):
    memory = load_memory()
    memory["last_conversation"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user_text,
        "assistant": assistant_reply,
    })
    memory["last_conversation"] = memory["last_conversation"][-10:]
    save_memory(memory)


# ==================== INTERFACE (interface.py runs as a separate process) ==================== #
def interface_running():
    return interface_proc is not None and interface_proc.poll() is None


def open_interface():
    global interface_proc
    if interface_running():
        return True
    if not os.path.exists(INTERFACE_PATH):
        speak("yaar, I could not find the interface file")
        return False
    try:
        interface_proc = subprocess.Popen([sys.executable, INTERFACE_PATH] + INTERFACE_ARGS, cwd=SCRIPT_DIR)
        print("Interface opened")
        return True
    except Exception as e:
        print("Interface start error:", e)
        speak("yaar, the interface failed to start")
        return False


def close_interface():
    global interface_proc
    if interface_running():
        try:
            interface_proc.terminate()
            interface_proc.wait(timeout=3)
        except Exception:
            try:
                interface_proc.kill()
            except Exception:
                pass
        interface_proc = None
        return True
    interface_proc = None
    return False


def shutdown_app():
    set_speaking(False)
    close_interface()
    threading.Timer(0.5, os._exit, args=(0,)).start()


# ==================== SPEAK ==================== #
def _tmp(suffix):
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.close()
    return f.name


def _rm(*paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


async def _edge_save(text, path):
    comm = edge_tts.Communicate(text, EDGE_VOICE, rate=EDGE_RATE, pitch=EDGE_PITCH, volume=EDGE_VOLUME)
    await comm.save(path)


def speak_edge(text):
    """Generate a neural voice and play it using the current operating system."""
    mp3 = None
    try:
        mp3 = _tmp(".mp3")
        asyncio.run(_edge_save(text, mp3))
        set_speaking(True)
        if sys.platform == "darwin":
            subprocess.run(["afplay", mp3], check=True)
        else:
            if not HAS_PYGAME:
                return False
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(mp3)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
        return True
    except Exception as e:
        print("Edge voice failed; using offline fallback:", e)
        return False
    finally:
        _rm(mp3)


def speak_platform(text):
    set_speaking(True)
    if sys.platform == "win32" and HAS_PYTTSX3:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    elif sys.platform == "darwin":
        subprocess.run(["say", text], check=False)
    else:
        print("[TTS] No compatible offline speech engine is installed.")


def speak(text):
    """Speak text using Edge neural voice, then a local OS voice as fallback."""
    try:
        message = str(text).replace("\\n", " ").strip().lstrip("-")
        if not message:
            return
        print("ADRAXO:", message)
        if TTS_ENGINE == "edge" and HAS_EDGE and speak_edge(message):
            return
        speak_platform(message)
    except Exception as e:
        print("Speech error:", e)
    finally:
        set_speaking(False)


def time_greeting():
    hour = datetime.now().hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"


# ==================== AI CHAT (Ollama) ==================== #
def _assistant_system_prompt():
    memory = load_memory()
    name = memory.get("name", "").strip()
    notes = memory.get("notes", [])
    recent = memory.get("last_conversation", [])[-6:]
    history = "\n".join(
        f"User: {item.get('user', '')}\nADRAXO: {item.get('assistant', '')}"
        for item in recent
    )
    return (
        f"You are ADRAXO, a friendly, capable desktop companion created by {CREATOR_NAME}. "
        "Talk naturally like a smart, supportive friend. Understand English, Hindi and Hinglish. "
        "Be warm, curious and proactive without being clingy. Give one useful suggestion when it genuinely helps. "
        "Keep voice replies concise; explain more when asked. Never claim an action happened unless a tool result confirms it. "
        "Do not call the user yaar.\n"
        f"User name: {name or 'not known'}\nSaved notes: {notes[-8:]}\n"
        f"Recent conversation:\n{history}"
    )


def ask_local_ai(prompt):
    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=[
            {"role": "system", "content": _assistant_system_prompt()},
            {"role": "user", "content": prompt},
        ])
        return response["message"]["content"].strip()
    except Exception as e:
        print("Ollama error:", repr(e))
        return "Yaar, mera local AI abhi respond nahi kar raha. Ollama check karte hain."


def plan_desktop_task(prompt):
    """Ask the local model for a constrained action plan. Only allowlisted actions execute."""
    system = _assistant_system_prompt() + """
You are also ADRAXO's desktop task planner. Convert the user's request into JSON ONLY:
{"reply":"short friendly sentence","suggestion":"optional useful suggestion or empty string","actions":[{"type":"...","value":"..."}]}
Allowed action types:
- open_app: value must be one of chrome, edge, notepad, calculator, explorer, settings, vscode, paint, task_manager
- open_url: value must be a complete http or https URL
- search_web: value is the search query
- create_folder: value is a simple folder name (no path)
- screenshot: value is empty
- volume_set: value is an integer from 0 to 100
- volume_up: value is an integer step from 1 to 50
- volume_down: value is an integer step from 1 to 50
- battery: value is empty
- system_info: value is empty
- type_text: value is the exact text to type in the currently focused window
- hotkey: value is one of ctrl+l, ctrl+t, ctrl+c, ctrl+v, ctrl+a, ctrl+z, ctrl+s, ctrl+f, win+e, esc, tab
- remember: value is a short note to save
- open_special_folder: value must be desktop, downloads, documents, pictures, or music
- find_file: value is the exact or partial file/folder name to search in Desktop, Documents, and Downloads
- open_file: value is a file name/path that ADRAXO must verify exists inside Desktop, Documents, Downloads, or Pictures before opening
- create_text_file: value is an object {"name":"filename.txt","content":"exact content"}; create on Desktop and never overwrite
Use up to 6 small actions in order. Prefer doing the task over merely explaining it. For normal conversation, questions, brainstorming, and advice, return actions [] and reply naturally like a friendly, thoughtful companion. Add one concise practical suggestion when it genuinely helps; put it in the optional "suggestion" field.
Understand natural Hinglish, Hindi and English. Infer common computer tasks from context, but ask one short clarification when a required detail is missing. Never claim an action succeeded before execution confirms it.
Never plan deleting, overwriting, sending messages, purchases, payments, shutdown, registry edits, shell commands, arbitrary code, security changes, or actions involving passwords/credentials. Do not run terminal commands. If the user asks for a risky/unsupported action, explain the limitation and offer a safe alternative.
For typing text, include type_text only when the user explicitly asks to type/paste/write it into the active app. ADRAXO will ask for confirmation before typing.
For file search/open, use find_file/open_file; never invent a path. For creating a text file, include exact user-requested content; if content is missing, ask a follow-up.
If a request is ambiguous, ask one short follow-up in reply and return actions [].
"""
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            format="json",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(response["message"]["content"])
        if not isinstance(data, dict):
            raise ValueError("Planner returned a non-object")
        actions = data.get("actions", [])
        if not isinstance(actions, list):
            actions = []
        return {
            "reply": str(data.get("reply", "")).strip(),
            "suggestion": str(data.get("suggestion", "")).strip(),
            "actions": [a for a in actions[:6] if isinstance(a, dict)],
        }
    except Exception as e:
        print("[Planner] Local task planning failed:", repr(e))
        return {"reply": "", "actions": []}


# ==================== BASIC ACTIONS ==================== #
def open_path(path):
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return True
    except Exception as e:
        print("Open path error:", e)
        return False


def open_folder_anywhere(name):
    try:
        roots = [os.path.join(os.path.expanduser("~"), x) for x in ("Desktop", "Documents", "Downloads")]
        found = None
        for root in roots:
            if not os.path.isdir(root):
                continue
            for current, dirs, _ in os.walk(root):
                dirs[:] = [d for d in dirs if d not in {"AppData", "node_modules", ".git", ".venv"}]
                match = next((d for d in dirs if d.lower() == name.lower()), None)
                if match:
                    found = os.path.join(current, match)
                    break
            if found:
                break
        if found:
            speak("Opening folder")
            open_path(found)
        else:
            speak("Folder not found")
    except Exception as e:
        print("Folder search error:", e)
        speak("Error while opening folder")


def create_folder(name):
    try:
        path = os.path.join(os.path.expanduser("~/Desktop"), name)
        if os.path.exists(path):
            speak("Folder already exists")
        else:
            os.makedirs(path)
            speak(f"Folder {name} created successfully")
    except Exception as e:
        print("Folder error:", e)
        speak("Error creating folder")


def play_song(song):
    """Opens YouTube search results for the song."""
    if not song:
        speak("Please tell me the song name.")
        return
    speak(f"Playing {song} on YouTube")
    webbrowser.open(f"https://www.youtube.com/results?search_query={urllib.parse.quote(song)}")


def take_screenshot():
    os.makedirs("screenshots", exist_ok=True)
    path = f"screenshots/screenshot_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
    if sys.platform == "darwin":
        subprocess.run(["screencapture", "-x", path], check=True)
    else:
        import pyautogui
        pyautogui.screenshot().save(path)
    open_path(os.path.abspath(path))
    return path


def take_photo():
    try:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            speak("Camera not found")
            return None
        speak("Opening camera. Get ready.")
        time.sleep(3)
        ret, frame = camera.read()
        camera.release()
        if not ret:
            speak("Failed to capture photo")
            return None
        os.makedirs("photos", exist_ok=True)
        path = f"photos/photo_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
        cv2.imwrite(path, frame)
        open_path(os.path.abspath(path))
        speak("Photo captured successfully")
        return path
    except Exception as e:
        print("Camera error:", e)
        speak("Error while taking photo")
        return None


PERMISSION_HINT = "Sorry yaar, I could not do that. Please allow Accessibility and Automation permission for Terminal."
VOLUME_STEP = 10


def run_osascript(script):
    try:
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            print("osascript error:", result.stderr.strip())
            return None
        return result.stdout.strip()
    except Exception as e:
        print("osascript exception:", e)
        return None


def _to_int(value, default=None):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def control_volume(mode, value=None):
    mode = str(mode or "").lower()
    step = _to_int(value)
    if sys.platform == "win32":
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            device = AudioUtilities.GetSpeakers()
            interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            current = int(volume.GetMasterVolumeLevelScalar() * 100)
            if mode == "mute":
                volume.SetMute(1, None)
                return "Muted"
            if mode == "unmute":
                volume.SetMute(0, None)
                return "Unmuted"
            if mode == "set":
                target = step if step is not None else current
            elif mode == "up":
                target = current + (step if step is not None else VOLUME_STEP)
            elif mode == "down":
                target = current - (step if step is not None else VOLUME_STEP)
            else:
                return "Volume direction not clear"
            target = max(0, min(100, target))
            volume.SetMasterVolumeLevelScalar(target / 100.0, None)
            return f"Volume set to {target} percent"
        except Exception as e:
            print("Windows volume control error:", e)
            return "Windows volume control is unavailable"
    if mode == "mute":
        run_osascript("set volume with output muted")
        return "Muted"
    if mode == "unmute":
        run_osascript("set volume without output muted")
        return "Unmuted"
    current = _to_int(run_osascript("output volume of (get volume settings)"), 50)
    if mode == "set":
        target = step if step is not None else current
    elif mode == "up":
        target = current + (step if step is not None else VOLUME_STEP)
    elif mode == "down":
        target = current - (step if step is not None else VOLUME_STEP)
    else:
        return "Volume direction not clear"
    target = max(0, min(100, target))
    if run_osascript(f"set volume output volume {target}") is None:
        return "Volume change failed"
    return f"Volume set to {target} percent"


def get_battery_status():
    try:
        if psutil is not None:
            battery = psutil.sensors_battery()
            if battery is not None:
                status = "charging" if battery.power_plugged else "not charging"
                reply = f"Battery is at {int(battery.percent)} percent and {status}"
                speak(reply)
                return reply
        if sys.platform == "darwin":
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r"(\d+)%", out)
            reply = f"Battery is at {m.group(1)} percent" if m else "I could not read the battery level"
        else:
            reply = "Battery status is unavailable"
    except Exception as e:
        print("Battery error:", e)
        reply = "I could not read the battery level"
    speak(reply)
    return reply


def open_app(app_name):
    if app_name == "youtube":
        reply = "Opening YouTube"
        speak(reply)
        webbrowser.open("https://youtube.com")
    elif app_name == "safari" and sys.platform == "darwin":
        reply = "Opening Safari"
        speak(reply)
        subprocess.run(["open", "-a", "Safari"])
    elif app_name == "chrome":
        reply = "Opening Chrome"
        speak(reply)
        if sys.platform == "win32":
            try:
                subprocess.Popen(["cmd", "/c", "start", "", "chrome"])
            except Exception:
                webbrowser.open("https://www.google.com")
        else:
            subprocess.run(["open", "-a", "Google Chrome"])
    else:
        reply = "Sorry yaar, I do not know that app"
        speak(reply)
    return reply


def introduce_yourself():
    name = load_memory().get("name", "").strip()
    known = f" I remember you, {name}." if name else ""
    speak(f"Hello. I am {ASSISTANT_NAME}. Created by {CREATOR_NAME}.{known} "
          "I am not just an assistant. I am fast, intelligent, and always watching. What is your command?")


# ==================== ACTIVE MODE ==================== #
def enter_active_mode():
    global conversation_mode
    conversation_mode = True


def exit_active_mode():
    global conversation_mode
    conversation_mode = False
    print("ADRAXO is idle. Say 'Hey ADRAXO' to resume.")


def run_active_listening_loop():
    print("[Active mode] Continuous listening ON...")
    while conversation_mode:
        command = listen_for_command()
        if command:
            process_command(command)
        else:
            time.sleep(0.05)


# ==================== COMMAND UNDERSTANDING ==================== #
FILLER_PHRASES = ["can you", "could you", "would you", "will you", "can u", "please", "kindly",
                  "zara", "jara", "ek baar", "yaar", "bhai", "mere liye", "for me", "hey", "okay", "ok", "vision", "adraxo"]
OPEN_WORDS = ["open", "launch", "start", "run", "kholo", "khol", "kholna", "kholiye", "kholdo",
              "khol do", "khol de", "chalu", "chalao", "chala do", "chalana"]
APP_ALIASES = {
    "youtube": ["youtube", "you tube"],
    "safari": ["safari"],
    "chrome": ["google chrome", "chrome", "crome"],
}
PLAY_WORDS = ["play", "bajao", "baja do", "bajana", "sunao", "suna do", "sunna", "lagao", "laga do"]
SONG_WORDS = ["song", "songs", "gana", "gaana", "gaane", "music"]
SEARCH_WORDS = ["search", "find", "look up", "dhundo", "dhundh", "dhoondo", "khojo", "khoj"]
CREATE_WORDS = ["create", "make", "new", "generate", "banao", "bana do", "bana", "naya", "nayi"]
CLEAR_WORDS = ["clear", "reset", "delete", "erase", "wipe", "mita", "hata", "bhula", "saaf"]
INTERFACE_WORDS = ["interface", "hologram", "holo gram", "holographic", "holo"]
VOLUME_WORDS = ["volume", "sound", "awaaz", "awaz", "avaaz", "aawaz"]
UP_WORDS = ["increase", "up", "raise", "badhao", "badha", "badhana", "zyada", "jyada", "tez", "louder", "more", "higher", "high"]
DOWN_WORDS = ["decrease", "down", "lower", "reduce", "kam", "kamm", "kum", "dheema", "dheemi", "less", "quieter", "low"]
NUM_WORDS = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
             "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
QUESTION_STARTS = ("what", "why", "how", "who", "when", "where", "which", "tell me", "explain",
                   "kya", "kaun", "kyun", "kyu", "kaise", "kitna", "kitne", "kab", "kahan", "batao")

SLEEP_RE = re.compile(r"\b(?:go to sleep|sleep mode|sleep now|sleep adraxo|adraxo sleep|stop listening|"
                      r"so jao|so ja|chup ho jao|chup ho ja|chup raho|take a break)\b")
STOP_RE = re.compile(r"\b(?:(?:stop|exit|quit|shut ?down|terminate|close|band)\s+(?:karo\s+)?adraxo|"
                     r"adraxo\s+(?:stop|exit|quit|shut ?down|terminate|band(?:\s+(?:karo|ho\s+jao|kar\s+do))?)|"
                     r"exit program|quit program)\b")


def _pattern(words):
    return r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"


def has_any(text, words):
    return re.search(_pattern(words), text) is not None


def strip_words(text, words):
    return re.sub(r"\s+", " ", re.sub(_pattern(words), " ", text)).strip()


def prepare_command(text):
    """Returns (raw, cmd): raw = lowercase without punctuation, cmd = raw without filler words."""
    raw = re.sub(r"[.,!?;:\"]", " ", text.lower())
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw, strip_words(raw, FILLER_PHRASES)


def find_app(text):
    best, best_len = None, 0
    for app_name, aliases in APP_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", text) and len(alias) > best_len:
                best, best_len = app_name, len(alias)
    return best


def looks_like_question(cmd):
    return cmd.startswith(QUESTION_STARTS) or cmd.endswith(" kya hai")


def parse_level_request(cmd):
    """Returns (mode, value): ('set', 0-100) / ('up'|'down', step|None) / (None, None)."""
    direction = "down" if has_any(cmd, DOWN_WORDS) else "up" if has_any(cmd, UP_WORDS) else None
    m = re.search(r"\bby\s+(\d{1,3})\b", cmd) or re.search(r"\b(\d{1,3})\s+(?:percent\s+)?se\b", cmd)
    if m and direction:
        return direction, min(100, int(m.group(1)))
    m = re.search(r"\b(\d{1,3})\b", cmd)
    if m:
        return "set", min(100, int(m.group(1)))
    for word, num in NUM_WORDS.items():
        if re.search(rf"\b{word}\b", cmd):
            return "set", num
    if has_any(cmd, ["full", "max", "maximum"]):
        return "set", 100
    if has_any(cmd, ["half"]):
        return "set", 50
    if has_any(cmd, ["min", "minimum"]):
        return "set", 0
    return (direction, None) if direction else (None, None)


def detect_intent(cmd, raw):
    """Rule-based intent detection. Returns (intent, args) or (None, {})."""
    toks = cmd.split()
    app_found = find_app(cmd)

    if SLEEP_RE.search(raw) or ("sleep" in toks and len(toks) <= 3):
        return "sleep", {}
    if STOP_RE.search(raw):
        return "stop", {}

    if has_any(cmd, ["battery"]):
        return "battery", {}

    if has_any(cmd, INTERFACE_WORDS):
        if has_any(cmd, ["close", "stop", "exit", "quit", "hide", "off", "band", "hatao", "hata", "kill"]):
            return "interface", {"action": "close"}
        return "interface", {"action": "open"}

    if has_any(cmd, ["unmute"]):
        return "volume", {"mode": "unmute", "value": None}
    if has_any(cmd, ["mute"]):
        return "volume", {"mode": "mute", "value": None}
    if has_any(cmd, VOLUME_WORDS):
        mode, value = parse_level_request(cmd)
        if mode:
            return "volume", {"mode": mode, "value": value}

    # memory: name
    if has_any(cmd, ["my name", "mera naam", "mera name", "call me"]):
        if has_any(cmd, ["what", "kya", "do you know", "batao", "pata", "who"]):
            return "get_name", {}
        m = re.search(r"(?:my name is|my name's|call me|mera naam|mera name)\s+(.+?)(?:\s+(?:hai|he|h|hain))?$", cmd)
        return "set_name", {"name": m.group(1).strip() if m else ""}

    # memory: notes / history
    m = re.search(r"\b(?:remember this|remember that|yaad rakho|yaad rakhna|note this|note down|note kar lo|note karo|note kar)\b\s*(?:ki\s+|that\s+)?(.*)$", cmd)
    if m:
        return "add_note", {"note": m.group(1).strip()}
    if has_any(cmd, ["notes"]):
        return ("clear_notes", {}) if has_any(cmd, CLEAR_WORDS) else ("show_notes", {})
    if has_any(cmd, ["what did we talk about", "last conversation", "previous conversation", "chat history",
                     "humne kya baat", "hamne kya baat", "pichli baat", "pehle kya baat"]):
        return "history", {}
    if has_any(cmd, ["memory"]) and has_any(cmd, CLEAR_WORDS):
        return "clear_memory", {}

    if has_any(cmd, ["tell me about yourself", "introduce yourself", "who are you", "what are you",
                     "apne bare mein", "apne baare mein", "apna parichay", "tum kaun ho", "aap kaun ho",
                     "kaun ho tum", "kaun ho aap"]):
        return "introduce", {}

    if has_any(cmd, ["screenshot", "screen shot", "screen capture", "capture screen", "capture the screen"]):
        return "screenshot", {}
    if has_any(cmd, ["photo", "picture", "selfie", "pic"]) and (
        has_any(cmd, ["take", "click", "capture", "nikalo", "nikal", "khicho", "kheencho", "le lo", "lo", "lena", "kar"])
        or "selfie" in toks
    ):
        return "take_photo", {}

    # folders
    if has_any(cmd, ["folder"]) and has_any(cmd, CREATE_WORDS):
        name = ""
        m = re.search(r"(?:named|called)\s+(.+)$", cmd)
        if m:
            name = m.group(1)
        else:
            m = re.search(r"(.+?)\s+(?:naam|name)\s+(?:ka|ki|se)\s+folder", cmd)
            if m:
                name = strip_words(m.group(1), CREATE_WORDS + ["a", "the", "ek", "folder"])
        return "create_folder", {"name": strip_words(name, ["folder", "on desktop", "desktop"]) if name else ""}
    if has_any(cmd, ["folder"]) and has_any(cmd, OPEN_WORDS + ["show", "dikhao", "dikha do", "find", "dhundo"]):
        name = strip_words(cmd, OPEN_WORDS + ["show", "dikhao", "dikha do", "find", "dhundo", "folder", "the", "my", "a",
                                              "ka", "ki", "ko", "me", "mein", "wala", "mera", "meri", "mujhe"])
        return "open_folder", {"name": name}

    # search
    if has_any(cmd, SEARCH_WORDS):
        platform = "youtube" if app_found == "youtube" else "google"
        query = strip_words(cmd, SEARCH_WORDS + ["youtube", "you tube", "google", "on", "in", "for", "at", "about",
                                                 "par", "pe", "per", "mein", "me", "se", "ko", "ka", "ki", "karo",
                                                 "kar", "do", "de", "kardo", "the", "a"])
        return "search", {"platform": platform, "query": query}

    # play song
    if has_any(cmd, PLAY_WORDS) or (has_any(cmd, SONG_WORDS) and has_any(cmd, OPEN_WORDS)):
        song = strip_words(cmd, PLAY_WORDS + OPEN_WORDS + SONG_WORDS + [
            "video", "youtube", "you tube", "on", "pe", "par", "per", "mujhe", "ek", "the", "a", "for", "me", "mein",
            "ka", "ki", "ko", "do", "de", "karo", "kar", "hai", "chahiye", "suna", "baja", "laga", "chala"])
        return "play_song", {"song": song}

    # open app
    if app_found and (has_any(cmd, OPEN_WORDS) or cmd in [a for al in APP_ALIASES.values() for a in al]):
        return "open_app", {"app": app_found}

    return None, {}


# ==================== SAFE DESKTOP TASK EXECUTION ==================== #
WINDOWS_APPS = {
    "chrome": "chrome", "edge": "msedge", "notepad": "notepad",
    "calculator": "calc", "explorer": "explorer", "settings": "ms-settings:",
    "vscode": "code", "paint": "mspaint", "task_manager": "taskmgr",
}
SAFE_HOTKEYS = {
    "ctrl+l": ("ctrl", "l"), "ctrl+t": ("ctrl", "t"),
    "ctrl+c": ("ctrl", "c"), "ctrl+v": ("ctrl", "v"), "ctrl+a": ("ctrl", "a"),
    "ctrl+z": ("ctrl", "z"), "ctrl+s": ("ctrl", "s"), "ctrl+f": ("ctrl", "f"),
    "win+e": ("win", "e"), "esc": ("esc",), "tab": ("tab",),
}


def _pyautogui():
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.15
    return pyautogui


def _confirm_voice(prompt):
    speak(prompt + " Say confirm to continue, or cancel.")
    answer = listen_for_command(timeout=6, phrase_time=4).lower().strip()
    return answer in {"confirm", "yes confirm", "haan confirm", "ha confirm", "yes", "haan"}


def _user_search_roots():
    home = os.path.expanduser("~")
    roots = [os.path.join(home, name) for name in ("Desktop", "Documents", "Downloads", "Pictures")]
    return [p for p in roots if os.path.isdir(p)]


def _find_user_file(query):
    query = os.path.basename(str(query or "").strip()).lower()
    if not query:
        return None
    for root in _user_search_roots():
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d.lower() not in {
                ".git", ".venv", "node_modules", "__pycache__", "appdata"
            }]
            for name in dirs + files:
                if query == name.lower() or query in name.lower():
                    return os.path.join(current, name)
    return None


def _safe_user_file_path(value):
    candidate = os.path.abspath(os.path.expanduser(str(value or "").strip().strip('"')))
    for root in _user_search_roots():
        try:
            if os.path.commonpath([candidate, os.path.abspath(root)]) == os.path.abspath(root):
                return candidate if os.path.isfile(candidate) else None
        except ValueError:
            continue
    return None


def execute_planned_action(action):
    kind = str(action.get("type", "")).lower().strip()
    raw_value = action.get("value", "")
    value = str(raw_value or "").strip() if not isinstance(raw_value, dict) else ""

    if kind == "open_app":
        app = WINDOWS_APPS.get(value.lower())
        if not app:
            return False, "That app is not in my approved app list."
        try:
            if app.endswith(":"):
                os.startfile(app)
            elif sys.platform == "win32":
                subprocess.Popen(["cmd.exe", "/c", "start", "", app], shell=False)
            else:
                subprocess.Popen([app])
            return True, f"Opened {value.replace('_', ' ')}."
        except Exception as e:
            return False, f"I couldn't open {value}: {e}"

    if kind == "open_special_folder":
        folders = {
            "desktop": "Desktop", "downloads": "Downloads", "documents": "Documents",
            "pictures": "Pictures", "music": "Music",
        }
        folder = folders.get(value.lower())
        if not folder:
            return False, "I don't recognize that standard folder."
        path = os.path.join(os.path.expanduser("~"), folder)
        if not os.path.isdir(path):
            return False, f"I couldn't find your {folder} folder."
        return open_path(path), f"Opened your {folder} folder."

    if kind == "find_file":
        found = _find_user_file(value)
        if not found:
            return False, f"I couldn't find a file or folder matching {value} in Desktop, Documents, or Downloads."
        return open_path(os.path.dirname(found) if os.path.isfile(found) else found), f"Found {os.path.basename(found)} and opened its location."

    if kind == "open_file":
        found = _safe_user_file_path(value) or _find_user_file(value)
        if not found:
            return False, f"I couldn't find {value} in your personal folders."
        return open_path(found), f"Opened {os.path.basename(found)}."

    if kind == "create_text_file":
        details = raw_value if isinstance(raw_value, dict) else {}
        name = os.path.basename(str(details.get("name", "")).strip())
        content = str(details.get("content", ""))
        if not name or name in {".", ".."} or len(name) > 120:
            return False, "That filename isn't valid."
        if not os.path.splitext(name)[1]:
            name += ".txt"
        if any(ch in name for ch in '<>:"/\\|?*'):
            return False, "That filename contains unsupported characters."
        path = os.path.join(os.path.expanduser("~/Desktop"), name)
        if os.path.exists(path):
            return False, f"{name} already exists on your Desktop; I didn't overwrite it."
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return True, f"Created {name} on your Desktop."

    if kind == "open_url":
        parsed = urllib.parse.urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False, "That doesn't look like a valid web address."
        webbrowser.open(value)
        return True, "Opened the website."

    if kind == "search_web":
        if not value:
            return False, "Tell me what you want to search."
        webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote(value))
        return True, f"Searching the web for {value}."

    if kind == "create_folder":
        name = re.sub(r'[<>:"/\\|?*]', "", value).strip(" .")
        if not name or name in {".", ".."} or len(name) > 70:
            return False, "That folder name isn't valid."
        path = os.path.join(os.path.expanduser("~/Desktop"), name)
        if os.path.exists(path):
            return False, f"A folder named {name} already exists on your Desktop; I didn't overwrite anything."
        os.makedirs(path)
        return True, f"Created {name} on your Desktop."

    if kind == "screenshot":
        path = take_screenshot()
        return bool(path), f"Screenshot saved at {path}." if path else "Screenshot failed."

    if kind in ("volume_set", "volume_up", "volume_down"):
        number = _to_int(value, 10)
        if kind == "volume_set":
            result = control_volume("set", max(0, min(100, number)))
        elif kind == "volume_up":
            result = control_volume("up", max(1, min(50, number)))
        else:
            result = control_volume("down", max(1, min(50, number)))
        return "failed" not in result.lower() and "unavailable" not in result.lower(), result

    if kind == "battery":
        battery = psutil.sensors_battery() if psutil is not None else None
        if battery is None:
            return False, "I couldn't read the battery status."
        state = "charging" if battery.power_plugged else "not charging"
        return True, f"Battery is {int(battery.percent)} percent and {state}."

    if kind == "system_info":
        if psutil is None:
            return False, "System information module is unavailable."
        cpu = psutil.cpu_percent(interval=0.4)
        ram = psutil.virtual_memory()
        disk = psutil.disk_usage(os.path.expanduser("~"))
        return True, f"CPU {cpu:.0f} percent, RAM {ram.percent:.0f} percent, storage used {disk.percent:.0f} percent."

    if kind == "remember":
        if not value:
            return False, "I didn't catch what to remember."
        memory = load_memory()
        memory.setdefault("notes", []).append(value[:500])
        memory["notes"] = memory["notes"][-50:]
        save_memory(memory)
        return True, "Got it. I've saved that note."

    if kind == "hotkey":
        keys = SAFE_HOTKEYS.get(value.lower())
        if not keys:
            return False, "That keyboard shortcut isn't on my safe shortcut list."
        try:
            _pyautogui().hotkey(*keys) if len(keys) > 1 else _pyautogui().press(keys[0])
            return True, f"Pressed {value}."
        except Exception as e:
            return False, f"Keyboard control failed: {e}"

    if kind == "type_text":
        if not value:
            return False, "I didn't receive any text to type."
        if not _confirm_voice(f"I am about to type this into the currently active window: {value[:180]}."):
            return False, "Typing cancelled."
        try:
            import pyperclip
            pyperclip.copy(value)
            _pyautogui().hotkey("ctrl", "v")
            return True, "Pasted the text into the active window."
        except Exception as e:
            return False, f"Typing failed. Check that pyperclip is installed and the active app accepts paste: {e}"

    return False, f"I don't have permission to perform the action '{kind}'."


def handle_smart_request(command):
    plan = plan_desktop_task(command)
    actions = plan.get("actions", [])
    if not actions:
        reply = plan.get("reply") or ask_local_ai(command)
        speak(reply)
        return reply

    results = []
    all_ok = True
    for action in actions:
        ok, result = execute_planned_action(action)
        results.append(result)
        all_ok = all_ok and ok
        if not ok:
            break
    summary = " ".join(results)
    friendly = plan.get("reply", "")
    suggestion = plan.get("suggestion", "")
    final_reply = (friendly + " " + summary).strip() if friendly else summary
    if not all_ok:
        final_reply += " Want to try a different way?"
    if suggestion and all_ok:
        final_reply += " One idea: " + suggestion
    speak(final_reply)
    return final_reply


# ==================== INTENT EXECUTION ==================== #
def ask_followup(question, timeout=8, phrase_time=8):
    speak(question)
    return listen_for_command(timeout=timeout, phrase_time=phrase_time)


def execute_intent(intent, args, original_command):
    reply = ""

    if intent == "open_app":
        reply = open_app(args.get("app"))

    elif intent == "interface":
        if str(args.get("action", "open")).lower() == "close":
            reply = "Interface closed" if close_interface() else "The interface is not running"
            speak(reply)
        elif interface_running():
            reply = "The interface is already running"
            speak(reply)
        else:
            reply = "Activating interface"
            speak(reply)
            open_interface()

    elif intent == "open_folder":
        name = str(args.get("name", "")).strip() or ask_followup("Which folder should I open?")
        if name:
            open_folder_anywhere(name.lower())
            reply = f"Tried to open folder {name}"
        else:
            reply = "I did not get the folder name"
            speak(reply)

    elif intent == "play_song":
        song = str(args.get("song", "")).strip()
        play_song(song)
        reply = f"Play request processed for {song}"

    elif intent == "search":
        platform = str(args.get("platform", "google")).lower()
        query = str(args.get("query", "")).strip() or ask_followup("What should I search for?", 8, 10)
        if query:
            encoded = urllib.parse.quote(query)
            if platform == "youtube":
                webbrowser.open(f"https://www.youtube.com/results?search_query={encoded}")
                reply = f"Searching YouTube for {query}"
            else:
                webbrowser.open(f"https://www.google.com/search?q={encoded}")
                reply = f"Searching Google for {query}"
        else:
            reply = "I did not get the search query"
        speak(reply)

    elif intent == "screenshot":
        path = take_screenshot()
        reply = f"Screenshot taken and saved at {path}"
        speak("Screenshot taken")

    elif intent == "take_photo":
        path = take_photo()
        reply = f"Photo captured and saved at {path}" if path else "Photo capture failed"

    elif intent == "create_folder":
        name = str(args.get("name", "")).strip() or ask_followup("What should I name the folder?", 10, 12)
        if name:
            create_folder(name.lower().strip())
            reply = f"Folder creation processed for {name}"
        else:
            reply = "I did not get the folder name"
            speak(reply)

    elif intent == "set_name":
        name = str(args.get("name", "")).strip().title()
        if name:
            memory = load_memory()
            memory["name"] = name
            save_memory(memory)
            reply = f"Okay yaar, I will remember that your name is {name}"
        else:
            reply = "Please tell me your name properly"
        speak(reply)

    elif intent == "get_name":
        name = load_memory().get("name", "").strip()
        reply = f"Your name is {name}" if name else "I do not know your name yet"
        speak(reply)

    elif intent == "add_note":
        note = str(args.get("note", "")).strip()
        if note:
            memory = load_memory()
            memory["notes"].append(note)
            save_memory(memory)
            reply = "Okay yaar, I saved that in memory"
        else:
            reply = "Please say something to remember"
        speak(reply)

    elif intent == "show_notes":
        notes = load_memory().get("notes", [])
        if notes:
            speak("Your saved notes are")
            for i, note in enumerate(notes, start=1):
                speak(f"Note {i}: {note}")
            reply = "Notes read"
        else:
            reply = "You do not have any saved notes"
            speak(reply)

    elif intent == "clear_notes":
        if _confirm_voice("This will permanently clear all saved notes. Do you want to continue?"):
            memory = load_memory()
            memory["notes"] = []
            save_memory(memory)
            reply = "All saved notes have been cleared."
        else:
            reply = "Okay, I kept your notes."
        speak(reply)

    elif intent == "history":
        conversations = load_memory().get("last_conversation", [])
        if conversations:
            speak("Here are your last conversations. Check the terminal.")
            for item in conversations:
                print("-" * 50)
                print("Time:", item.get("time", "Unknown"))
                print("You:", item.get("user", ""))
                print("ADRAXO:", item.get("vision", ""))
            reply = "Conversations shown"
        else:
            reply = "No previous conversation found"
            speak(reply)

    elif intent == "clear_memory":
        if _confirm_voice("This will erase your saved name, notes and recent conversation history. Do you want to continue?"):
            save_memory({"name": "", "notes": [], "last_conversation": []})
            reply = "Memory cleared."
        else:
            reply = "No problem. Your memory is unchanged."
        speak(reply)

    elif intent == "introduce":
        introduce_yourself()
        reply = "Introduction completed"

    elif intent == "volume":
        reply = control_volume(args.get("mode"), args.get("value"))

    elif intent == "battery":
        reply = get_battery_status()

    elif intent == "sleep":
        reply = "Understood yaar. Going to sleep. Say Hey ADRAXO to wake me up."
        speak(reply)
        exit_active_mode()

    elif intent == "stop":
        if _confirm_voice("Do you want me to close ADRAXO now?"):
            reply = "Closing ADRAXO. See you soon."
            speak(reply)
            save_conversation(original_command, reply)
            raise SystemExit
        reply = "All good. I'm staying here."
        speak(reply)

    return reply


def process_command(command):
    original = command.strip()
    try:
        raw, cmd = prepare_command(original)
        intent, args = detect_intent(cmd, raw)

        compound_request = has_any(raw, [" and ", " then ", " also ", " aur ", " phir ", " uske baad "])
        if intent is None or compound_request:
            if len(cmd.split()) < 2:
                print(f"Ignored short/noisy input: {cmd}")
                return
            print("[Task planner] Understanding request...")
            speak("Ek second, let me figure that out.")
            reply = handle_smart_request(original)
        else:
            print(f"[Intent] {intent} {args}")
            reply = execute_intent(intent, args, original)

        save_conversation(original, reply)

    except SystemExit:
        raise
    except Exception as e:
        print("Command error:", e)
        speak("Error yaar")
        save_conversation(original, "Error yaar")


# ==================== DOUBLE CLAP DETECTION ==================== #
def calculate_rms(data):
    count = len(data) // 2
    if count == 0:
        return 0
    shorts = struct.unpack(f"{count}h", data)
    return math.sqrt(sum(s * s for s in shorts) / count)


def find_input_device_index(pa):
    for i in range(pa.get_device_count()):
        try:
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                print(f"[Clap detector] Using device [{i}]: {info.get('name', 'Unknown')}")
                return i
        except Exception:
            continue
    print("[Clap detector] No valid input device found.")
    return None


def check_clap_device_available():
    try:
        pa = pyaudio.PyAudio()
        idx = find_input_device_index(pa)
        pa.terminate()
        return idx is not None
    except Exception as e:
        print(f"[Clap detector] PyAudio check failed: {e}")
        return False


def detect_double_clap():
    """Runs in a thread. After one successful double clap it releases the mic and exits."""
    try:
        pa = pyaudio.PyAudio()
        device_index = find_input_device_index(pa)
        if device_index is None:
            pa.terminate()
            return
        stream = pa.open(format=AUDIO_FORMAT, channels=AUDIO_CHANNELS, rate=AUDIO_RATE, input=True,
                         input_device_index=device_index, frames_per_buffer=AUDIO_CHUNK)
    except Exception as e:
        print(f"[Clap detector] Could not open audio stream: {e}")
        return

    def close_stream():
        for fn in (stream.stop_stream, stream.close, pa.terminate):
            try:
                fn()
            except Exception:
                pass

    print("Clap detector running. Clap twice to activate ADRAXO...")
    clap_count, first_clap_time, last_clap_time = 0, 0.0, 0.0

    while True:
        if initial_clap_activation_done:
            close_stream()
            return
        try:
            data = stream.read(AUDIO_CHUNK, exception_on_overflow=False)
        except Exception:
            time.sleep(0.01)
            continue

        now = time.time()
        if calculate_rms(data) > CLAP_THRESHOLD:
            if now - last_clap_time < CLAP_DEBOUNCE:
                continue
            last_clap_time = now
            if clap_count == 0:
                clap_count, first_clap_time = 1, now
            else:
                elapsed = now - first_clap_time
                if elapsed < CLAP_MIN_INTERVAL:
                    continue
                if elapsed <= CLAP_MAX_INTERVAL:
                    print("Double clap confirmed!")
                    clap_trigger_event.set()
                    close_stream()
                    return
                clap_count, first_clap_time = 1, now      # too slow: treat as a new first clap
        elif clap_count == 1 and (now - first_clap_time) > CLAP_MAX_INTERVAL:
            clap_count = 0


# ==================== MAIN ==================== #
def is_wake_phrase(text):
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text.lower())).strip()
    return any(p in t for p in WAKE_PHRASES) or t in ("adraxo", "hey adraxo")


def start_adraxo():
    """Launch the interface and begin listening immediately."""
    calibrate_microphone_once(force=True)
    print("ADRAXO is ready. Speak a command now.")
    open_interface()
    time.sleep(0.8)
    speak(f"{time_greeting()}. ADRAXO online. I am listening. What can I do for you?")
    enter_active_mode()
    run_active_listening_loop()


def main():
    try:
        start_adraxo()
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        shutdown_app()


if __name__ == "__main__":
    main()
