import os
import requests
from playsound import playsound

API_KEY = os.getenv("ELEVENLABS_API_KEY")
if not API_KEY:
    raise ValueError("ELEVENLABS_API_KEY is niet gezet")

VOICE_ID = "pNInz6obpgDQGcFmaJgB"
URL = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}"

headers = {
    "xi-api-key": API_KEY,
    "Content-Type": "application/json",
    "Accept": "audio/mpeg",
}

payload = {
    "text": "Jarvis online. Systems ready.",
    "model_id": "eleven_flash_v2_5",
}

response = requests.post(URL, json=payload, headers=headers, timeout=120)
response.raise_for_status()

with open("jarvis_test.mp3", "wb") as f:
    f.write(response.content)

playsound("jarvis_test.mp3")
print("done")