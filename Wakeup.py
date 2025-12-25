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
                print("Wake word detected! Responding...")
                
                # Play responsive acknowledgment
                try:
                    import asyncio
                    import edge_tts
                    import pygame
                    
                    async def speak_ack():
                        communicate = edge_tts.Communicate("Yes, how can I help?", "en-US-AvaNeural")
                        await communicate.save("ack_temp.mp3")
                        # Note: mixer is initialized in main.py
                        pygame.mixer.music.load("ack_temp.mp3")
                        pygame.mixer.music.play()
                        while pygame.mixer.music.get_busy():
                            await asyncio.sleep(0.1)
                        pygame.mixer.music.unload()
                        try: os.remove("ack_temp.mp3")
                        except: pass
                    
                    asyncio.run(speak_ack())
                except Exception as e:
                    print(f"Ack audio error: {e}")
                
                print("Listening for command...")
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
