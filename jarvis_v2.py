"""
Jarvis v2 — Enhanced voice assistant for Windows 11

New in v2:
  - Always-listening wake word ("Jarvis") — no Enter needed
  - Conversation memory (last 6 turns kept in context)
  - Spotify playback control (play/pause/skip/volume)
  - More Windows commands (VS Code, weather, volume, lock screen, ...)
  - Weather via wttr.in (no API key required)

Dependencies:
  pip install sounddevice faster-whisper numpy requests spotipy elevenlabs

Spotify setup:
  1. Go to https://developer.spotify.com/dashboard and create an app
  2. Set Redirect URI to http://localhost:8888/callback
  3. Set environment variables:
       setx SPOTIPY_CLIENT_ID "your_client_id"
       setx SPOTIPY_CLIENT_SECRET "your_client_secret"

ElevenLabs setup:
  setx ELEVENLABS_API_KEY "your_key"
"""

import os
import subprocess
import tempfile
import wave
import time
from collections import deque

import numpy as np
import sounddevice as sd
import requests
from faster_whisper import WhisperModel

# ── Settings ────────────────────────────────────────────────────────────────

OLLAMA_MODEL = "llama3.1"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

ELEVENLABS_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"

SAMPLE_RATE = 16000
MIC_CHANNELS = 1

# Wake word detection: short clips scanned for trigger word
WAKE_CLIP_SECONDS = 2
COMMAND_RECORD_SECONDS = 6
MIC_SILENCE_THRESHOLD = 20

WAKE_WORDS = ["jarvis"]
STOP_WORDS = ["stop", "exit", "quit", "shutdown", "shut down"]

# Conversation memory: how many past turns to keep in the prompt
MEMORY_TURNS = 6

# ── Whisper ──────────────────────────────────────────────────────────────────

print("Loading Whisper model...")
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")


def transcribe(wav_path: str) -> str:
    segments, _ = whisper_model.transcribe(wav_path, language="en")
    return " ".join(s.text for s in segments).strip()


# ── Audio helpers ─────────────────────────────────────────────────────────────

def record_audio(seconds: float) -> np.ndarray | None:
    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=MIC_CHANNELS,
        dtype="int16",
    )
    sd.wait()
    if int(np.abs(audio).mean()) < MIC_SILENCE_THRESHOLD:
        return None
    return audio


def save_wav(audio: np.ndarray) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(MIC_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    return tmp.name


def record_and_transcribe(seconds: float) -> str:
    audio = record_audio(seconds)
    if audio is None:
        return ""
    wav = save_wav(audio)
    try:
        return transcribe(wav)
    finally:
        try:
            os.remove(wav)
        except Exception:
            pass


# ── TTS ───────────────────────────────────────────────────────────────────────

def speak(text: str) -> None:
    print(f"Jarvis: {text}")
    api_key = os.getenv("ELEVENLABS_API_KEY")

    if not api_key:
        # Fallback to pyttsx3 if ElevenLabs key is missing
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"  (TTS error: {e})")
        return

    try:
        from elevenlabs.client import ElevenLabs
        from elevenlabs.play import play

        client = ElevenLabs(api_key=api_key)
        audio = client.text_to_speech.convert(
            voice_id=ELEVENLABS_VOICE_ID,
            model_id=ELEVENLABS_MODEL_ID,
            text=text,
        )
        play(audio)
    except Exception as e:
        print(f"  (ElevenLabs error: {e})")


# ── Ollama brain with memory ──────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Jarvis, a voice assistant running on Windows 11.
Keep answers short and natural for speech — one or two sentences max.
Do not use markdown, bullet points, or lists.
Do not say you cannot do things; if unsure, give your best short answer."""


def ask_ollama(user_text: str, history: deque) -> str:
    # Build a conversation block from memory
    convo = ""
    for role, msg in history:
        label = "User" if role == "user" else "Jarvis"
        convo += f"{label}: {msg}\n"
    convo += f"User: {user_text}\nJarvis:"

    prompt = f"{SYSTEM_PROMPT}\n\n{convo}"

    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as e:
        return f"Ollama error: {e}"


# ── Spotify control ───────────────────────────────────────────────────────────

_spotify = None


def get_spotify():
    global _spotify
    if _spotify is not None:
        return _spotify

    client_id = os.getenv("SPOTIPY_CLIENT_ID")
    client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")

    if not client_id or not client_secret:
        return None

    try:
        import spotipy
        from spotipy.oauth2 import SpotifyOAuth

        _spotify = spotipy.Spotify(
            auth_manager=SpotifyOAuth(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri="http://localhost:8888/callback",
                scope="user-modify-playback-state user-read-playback-state",
            )
        )
        return _spotify
    except Exception as e:
        print(f"Spotify init error: {e}")
        return None


def handle_spotify(text: str) -> str | None:
    sp = get_spotify()
    if sp is None:
        return "Spotify is not set up. Set SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET."

    try:
        if any(p in text for p in ["pause music", "stop music", "pause spotify"]):
            sp.pause_playback()
            return "Pausing Spotify."

        if any(p in text for p in ["play music", "resume music", "resume spotify", "unpause"]):
            sp.start_playback()
            return "Resuming Spotify."

        if any(p in text for p in ["next song", "skip song", "next track"]):
            sp.next_track()
            return "Skipping to next track."

        if any(p in text for p in ["previous song", "last song", "go back"]):
            sp.previous_track()
            return "Going to previous track."

        if "volume up" in text:
            current = sp.current_playback()
            if current:
                vol = min(100, current["device"]["volume_percent"] + 20)
                sp.volume(vol)
                return f"Volume set to {vol} percent."

        if "volume down" in text:
            current = sp.current_playback()
            if current:
                vol = max(0, current["device"]["volume_percent"] - 20)
                sp.volume(vol)
                return f"Volume set to {vol} percent."

        if "what's playing" in text or "what is playing" in text:
            current = sp.current_playback()
            if current and current.get("item"):
                track = current["item"]["name"]
                artist = current["item"]["artists"][0]["name"]
                return f"Playing {track} by {artist}."
            return "Nothing is playing right now."

        if "play " in text:
            query = text.split("play ", 1)[-1].strip()
            results = sp.search(q=query, limit=1, type="track")
            tracks = results["tracks"]["items"]
            if tracks:
                uri = tracks[0]["uri"]
                sp.start_playback(uris=[uri])
                name = tracks[0]["name"]
                artist = tracks[0]["artists"][0]["name"]
                return f"Playing {name} by {artist}."
            return f"Could not find {query} on Spotify."

    except Exception as e:
        return f"Spotify error: {e}"

    return None


# ── Weather ───────────────────────────────────────────────────────────────────

def get_weather(text: str) -> str | None:
    if "weather" not in text:
        return None

    # Try to extract a city name after "in" or "for"
    city = "Amsterdam"  # default
    for word in ["in ", "for "]:
        if word in text:
            city = text.split(word, 1)[-1].strip().split()[0]
            break

    try:
        resp = requests.get(
            f"https://wttr.in/{city}?format=3", timeout=8
        )
        if resp.status_code == 200:
            return resp.text.strip()
    except Exception:
        pass

    return "I could not fetch the weather right now."


# ── Windows actions ───────────────────────────────────────────────────────────

def run_windows_action(text: str) -> str | None:
    t = text.lower().strip()

    # Apps
    app_map = {
        "open notepad": ["notepad.exe"],
        "open calculator": ["calc.exe"],
        "open paint": ["mspaint.exe"],
        "open task manager": ["taskmgr.exe"],
        "open vs code": ["code"],
        "open visual studio code": ["code"],
        "open file explorer": ["explorer.exe"],
    }
    for phrase, cmd in app_map.items():
        if phrase in t:
            name = phrase.replace("open ", "").title()
            try:
                subprocess.Popen(cmd)
                return f"Opening {name}."
            except FileNotFoundError:
                return f"Could not find {name}."

    # Browser targets
    browser_map = {
        "open youtube": "https://youtube.com",
        "open google": "https://google.com",
        "open github": "https://github.com",
        "open gmail": "https://mail.google.com",
        "open reddit": "https://reddit.com",
        "open twitter": "https://twitter.com",
        "open spotify": "https://open.spotify.com",
        "open chrome": None,
    }
    for phrase, url in browser_map.items():
        if phrase in t:
            if url:
                subprocess.Popen(["powershell", "-Command", f"Start-Process '{url}'"], shell=True)
                return f"Opening {phrase.replace('open ', '').title()}."
            else:
                subprocess.Popen(["powershell", "-Command", "Start-Process chrome"], shell=True)
                return "Opening Chrome."

    # Folders
    if "open desktop" in t:
        path = os.path.join(os.path.expanduser("~"), "Desktop")
        subprocess.Popen(["explorer.exe", path])
        return "Opening Desktop."
    if "open downloads" in t:
        path = os.path.join(os.path.expanduser("~"), "Downloads")
        subprocess.Popen(["explorer.exe", path])
        return "Opening Downloads."
    if "open documents" in t:
        path = os.path.join(os.path.expanduser("~"), "Documents")
        subprocess.Popen(["explorer.exe", path])
        return "Opening Documents."

    # System
    if "lock screen" in t or "lock the screen" in t:
        subprocess.Popen(["rundll32.exe", "user32.dll,LockWorkStation"])
        return "Locking the screen."
    if "empty recycle bin" in t:
        subprocess.Popen(["powershell", "-Command", "Clear-RecycleBin -Force"], shell=True)
        return "Emptying the Recycle Bin."
    if "take a screenshot" in t or "screenshot" in t:
        subprocess.Popen(["powershell", "-Command", "Start-Process ms-screenclip:"], shell=True)
        return "Opening the screenshot tool."
    if "mute" in t:
        subprocess.Popen(
            ["powershell", "-Command",
             "(New-Object -ComObject WScript.Shell).SendKeys([char]173)"],
            shell=True,
        )
        return "Toggling mute."

    if "create folder" in t and "desktop" in t:
        path = os.path.join(os.path.expanduser("~"), "Desktop", "Jarvis Folder")
        os.makedirs(path, exist_ok=True)
        return "Created a folder called Jarvis Folder on your Desktop."

    return None


# ── Wake word listener ────────────────────────────────────────────────────────

def wait_for_wake_word() -> None:
    print("\nListening for wake word... (say 'Jarvis')")
    while True:
        text = record_and_transcribe(WAKE_CLIP_SECONDS)
        if not text:
            continue
        if any(w in text.lower() for w in WAKE_WORDS):
            print(f"  [wake word detected in: '{text}']")
            return


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    history: deque = deque(maxlen=MEMORY_TURNS)

    speak("Jarvis online. Say Jarvis to wake me up.")

    while True:
        try:
            wait_for_wake_word()
            speak("Yes?")

            print(f"Listening for command ({COMMAND_RECORD_SECONDS}s)...")
            user_text = record_and_transcribe(COMMAND_RECORD_SECONDS)

            if not user_text:
                speak("I did not catch that.")
                continue

            print(f"You: {user_text}")
            lower = user_text.lower()

            if any(w in lower for w in STOP_WORDS):
                speak("Shutting down. Goodbye.")
                break

            # Priority: Windows action → Spotify → Weather → Ollama
            response = (
                run_windows_action(lower)
                or handle_spotify(lower)
                or get_weather(lower)
            )

            if response is None:
                response = ask_ollama(user_text, history)

            if not response:
                response = "I do not have an answer for that."

            # Update memory
            history.append(("user", user_text))
            history.append(("assistant", response))

            speak(response)

        except KeyboardInterrupt:
            print("\nInterrupted.")
            speak("Jarvis stopped.")
            break
        except Exception as e:
            print(f"Error: {e}")
            speak("Something went wrong.")


if __name__ == "__main__":
    main()
