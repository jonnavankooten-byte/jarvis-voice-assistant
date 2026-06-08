import os
import tempfile
import wave
import requests
import sounddevice as sd
import whisper
import pyttsx3

SAMPLERATE = 16000
CHANNELS = 1
DTYPE = "int16"
RECORD_SECONDS = 5
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "llama3"
WHISPER_MODEL = "base"


def speak(engine, text: str) -> None:
    print(f"Jarvis: {text}")
    engine.say(text)
    engine.runAndWait()


def record_audio(seconds: int = RECORD_SECONDS):
    print(f"\nListening for {seconds} seconds...")
    audio = sd.rec(
        int(seconds * SAMPLERATE),
        samplerate=SAMPLERATE,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    sd.wait()
    return audio


def save_wav(audio) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()

    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 bytes
        wf.setframerate(SAMPLERATE)
        wf.writeframes(audio.tobytes())

    return tmp.name


def transcribe_audio(model, wav_path: str) -> str:
    result = model.transcribe(wav_path)
    text = result["text"].strip()
    return text


def ask_ollama(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "").strip()


def main():
    print("Loading Whisper model...")
    whisper_model = whisper.load_model(WHISPER_MODEL)

    print("Starting voice engine...")
    engine = pyttsx3.init()
    engine.setProperty("rate", 180)

    system_prompt = (
        "You are Jarvis, a concise helpful desktop voice assistant running on Windows 11. "
        "Keep answers short and natural for speech. "
        "Do not use markdown or bullet points."
    )

    speak(engine, "Jarvis online.")

    while True:
        try:
            user_input = input(
                "\nPress ENTER to talk, or type q and press ENTER to quit: "
            ).strip().lower()

            if user_input == "q":
                speak(engine, "Shutting down.")
                break

            audio = record_audio()
            wav_path = save_wav(audio)

            try:
                text = transcribe_audio(whisper_model, wav_path)
            finally:
                if os.path.exists(wav_path):
                    os.remove(wav_path)

            if not text:
                speak(engine, "I did not catch that.")
                continue

            print(f"You: {text}")

            lower_text = text.lower()
            if lower_text in {"stop", "exit", "quit", "shutdown"}:
                speak(engine, "Shutting down.")
                break

            full_prompt = f"{system_prompt}\n\nUser: {text}\nJarvis:"
            reply = ask_ollama(full_prompt)

            if not reply:
                reply = "I did not get a response from Ollama."

            speak(engine, reply)

        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            speak(engine, "Shutting down.")
            break
        except requests.exceptions.RequestException as e:
            print(f"Network/Ollama error: {e}")
            speak(engine, "I cannot reach Ollama right now.")
        except Exception as e:
            print(f"Error: {e}")
            speak(engine, "Something went wrong.")


if __name__ == "__main__":
    main()