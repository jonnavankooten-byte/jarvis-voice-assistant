import queue
import tempfile
import wave

import sounddevice as sd
import whisper
import pyttsx3


def record_audio(seconds=5, samplerate=16000):
    print(f"Listening for {seconds} seconds...")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()
    return audio, samplerate


def save_wav(audio, samplerate):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(audio.tobytes())
    return tmp.name


def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def main():
    model = whisper.load_model("base")

    audio, samplerate = record_audio(seconds=5)
    wav_path = save_wav(audio, samplerate)

    print("Transcribing...")
    result = model.transcribe(wav_path)
    text = result["text"].strip()

    print("You said:", text)

    reply = f"You said: {text}"
    print("Assistant:", reply)
    speak(reply)


if __name__ == "__main__":
    main()