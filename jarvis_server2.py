import os
import json
import queue
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import requests
from faster_whisper import WhisperModel


# =========================
# SETTINGS
# =========================

OLLAMA_MODEL = "llama3.1"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

ELEVENLABS_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"

SAMPLE_RATE = 16000
RECORD_SECONDS = 5
MIC_CHANNELS = 1

WAKE_WORDS = ["jarvis"]
STOP_WORDS = ["stop", "exit", "quit", "shutdown", "shut down"]

BASE_DIR = Path(__file__).parent


# =========================
# VOICE OUT - ELEVENLABS
# =========================

def speak(text):
    print(f"Jarvis: {text}")

    api_key = os.getenv("ELEVENLABS_API_KEY")

    if not api_key:
        print("Missing ELEVENLABS_API_KEY. Set it with:")
        print('setx ELEVENLABS_API_KEY "YOUR_KEY_HERE"')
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
        print(f"ElevenLabs audio error: {e}")


# =========================
# MICROPHONE RECORDING
# =========================

def record_audio(seconds=RECORD_SECONDS):
    print("Listening... Speak now.")

    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=MIC_CHANNELS,
        dtype="int16"
    )

    sd.wait()

    mic_level = int(np.abs(audio).mean())
    print(f"Mic level: {mic_level}")

    if mic_level < 20:
        return None

    return audio


def save_wav(audio):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    temp_path = temp_file.name
    temp_file.close()

    with wave.open(temp_path, "wb") as wf:
        wf.setnchannels(MIC_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())

    return temp_path


# =========================
# SPEECH TO TEXT
# =========================

print("Loading Whisper model...")
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")


def transcribe(audio_path):
    segments, info = whisper_model.transcribe(audio_path, language="en")

    text_parts = []
    for segment in segments:
        text_parts.append(segment.text)

    text = " ".join(text_parts).strip()
    return text


# =========================
# OLLAMA BRAIN
# =========================

def ask_ollama(user_text):
    system_prompt = """
You are Jarvis, a desktop AI assistant on a Windows PC.

You can help with:
- opening apps
- suggesting commands
- coding help
- file organization
- automation ideas
- general assistant tasks

Keep answers short and practical.
Do not pretend you performed actions unless you actually give a command or explain how.
"""

    prompt = f"{system_prompt}\n\nUser: {user_text}\nJarvis:"

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    except Exception as e:
        return f"Ollama error: {e}"


# =========================
# SAFE WINDOWS ACTIONS
# =========================

def run_windows_action(command_text):
    text = command_text.lower().strip()

    if "open notepad" in text:
        subprocess.Popen(["notepad.exe"])
        return "Opening Notepad."

    if "open calculator" in text:
        subprocess.Popen(["calc.exe"])
        return "Opening Calculator."

    if "open spotify" in text:
        subprocess.Popen(
            ["powershell", "-Command", "Start-Process spotify:"],
            shell=True
        )
        return "Opening Spotify."

    if "open chrome" in text:
        subprocess.Popen(
            ["powershell", "-Command", "Start-Process chrome"],
            shell=True
        )
        return "Opening Chrome."

    if "open youtube" in text:
        subprocess.Popen(
            ["powershell", "-Command", "Start-Process 'https://youtube.com'"],
            shell=True
        )
        return "Opening YouTube."

    if "open desktop" in text:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        subprocess.Popen(["explorer.exe", desktop])
        return "Opening Desktop."

    if "open downloads" in text:
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        subprocess.Popen(["explorer.exe", downloads])
        return "Opening Downloads."

    if "create folder" in text and "desktop" in text:
        folder_path = os.path.join(os.path.expanduser("~"), "Desktop", "Jarvis Folder")
        os.makedirs(folder_path, exist_ok=True)
        return "I created a folder on your Desktop called Jarvis Folder."

    return None


# =========================
# MAIN LOOP
# =========================

def main():
    speak("Jarvis online.")

    while True:
        try:
            audio = record_audio()

            if audio is None:
                speak("I did not hear anything.")
                continue

            wav_path = save_wav(audio)
            user_text = transcribe(wav_path)

            try:
                os.remove(wav_path)
            except Exception:
                pass

            print(f"You: {user_text}")

            if not user_text:
                speak("I did not understand.")
                continue

            lower_text = user_text.lower()

            if any(word in lower_text for word in STOP_WORDS):
                speak("Shutting down.")
                break

            # Optional wake word behavior:
            # If you want Jarvis to only respond when you say "Jarvis",
            # uncomment these lines:
            #
            # if not any(wake in lower_text for wake in WAKE_WORDS):
            #     print("Wake word not detected.")
            #     continue

            action_response = run_windows_action(user_text)

            if action_response:
                speak(action_response)
                continue

            answer = ask_ollama(user_text)

            if not answer:
                answer = "I do not have an answer for that."

            speak(answer)

        except KeyboardInterrupt:
            speak("Jarvis stopped.")
            break

        except Exception as e:
            print("Jarvis error:", e)
            speak("Something went wrong.")


if __name__ == "__main__":
    main()