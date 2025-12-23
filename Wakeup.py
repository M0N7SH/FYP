import pvporcupine
import sounddevice as sd
import struct
import vosk
import queue
import json
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()
ACCESS_KEY = os.getenv("PICOVOICE_ACCESS_KEY")

# --------------------
# Audio queue
# --------------------
audio_q = queue.Queue()

# --------------------
# Audio Callback
# --------------------
def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_q.put(bytes(indata))

# --------------------
# Listen for command after wake word
# --------------------
def listen_command(recognizer):
    """
    Listens to audio queue and returns recognized text from Vosk.
    """
    result_text = ""
    while True:
        data = audio_q.get()
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            result_text = result.get("text", "")
            break
    return result_text

# --------------------
# Main function
# --------------------
def get_command(wake_word="computer", vosk_model_path=r"D:\College\FYP\FYP\models\vosk-model-en-in-0.5"):
    """
    Listens for the wake word, then records command and returns it.
    """
    # Setup Porcupine
    porcupine = pvporcupine.create(
        access_key=ACCESS_KEY,
        keywords=[wake_word]
    )

    # Setup Vosk
    vosk_model = vosk.Model(vosk_model_path)
    recognizer = vosk.KaldiRecognizer(vosk_model, 16000)

    print(f"Listening for wake word '{wake_word}'...")

    with sd.RawInputStream(samplerate=16000, blocksize=512, dtype='int16',
                           channels=1, callback=audio_callback):
        while True:
            data = audio_q.get()
            pcm = struct.unpack_from("h" * (len(data)//2), data)

            # Detect wake word
            keyword_index = porcupine.process(pcm)
            if keyword_index >= 0:
                print("Wake word detected! Listening for command...")
                command = listen_command(recognizer)
                if command:
                    print(f"Recognized command: {command}")
                    return command  # return the recognized command

# --------------------
# Example usage
# --------------------
if __name__ == "__main__":
    command = get_command()
    print("Final command captured:", command)
