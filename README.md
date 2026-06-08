# Jarvis Voice Assistant

A local voice assistant for Windows 11 that listens via microphone, transcribes speech with Whisper, and responds using a local Ollama LLM.

## How it works

1. **Speech-to-text** — OpenAI Whisper (or faster-whisper) transcribes your voice locally
2. **Brain** — Your prompt is sent to a local [Ollama](https://ollama.com) model (llama3 / llama3.1)
3. **Text-to-speech** — Response is spoken back via pyttsx3 (offline) or ElevenLabs (cloud)

## Files

| File | Description |
|------|-------------|
| `jarvis_full.py` | Standalone version using pyttsx3 for offline TTS |
| `jarvis_server.py` | Enhanced version with ElevenLabs TTS and Windows actions |
| `jarvis_server2.py` | Alternate server build |
| `jarvis_test.py` | Quick mic + Whisper smoke test |
| `eleven_test.py` | ElevenLabs API connectivity test |

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally with `llama3` or `llama3.1` pulled
- A microphone

```
pip install sounddevice whisper faster-whisper pyttsx3 requests numpy
```

For ElevenLabs TTS, set your API key:
```
setx ELEVENLABS_API_KEY "your_key_here"
```

## Usage

```bash
python jarvis_full.py
```

Press **Enter** to record, speak, and Jarvis will reply. Type `q` to quit.
