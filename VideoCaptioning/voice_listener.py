import os
import queue
import sys
import time
import threading
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Set HF_HOME for D: drive storage
os.environ["HF_HOME"] = "d:/huggingface_cache"

class VoiceListener:
    def __init__(self, model_size="tiny", device="cuda", compute_type="float16"):
        print(f"Loading Speech-to-Text model ({model_size})...")
        try:
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type, download_root="d:/huggingface_cache/whisper")
        except Exception as e:
            print(f"Error loading Faster-Whisper on GPU: {e}. Falling back to CPU.")
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8", download_root="d:/huggingface_cache/whisper")
        
        self.audio_queue = queue.Queue()
        self.is_listening = False
        self.query_queue = queue.Queue() # To store final transcribed text
        
        # Audio settings
        self.sample_rate = 16000
        self.chunk_duration = 0.5 # Seconds
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)
        
        # Silence detection settings
        self.silence_threshold = 0.01 # Adjust based on mic quality
        self.silence_duration = 1.0 # Wait for 1 second of silence to transcribe
        
    def _audio_callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        self.audio_queue.put(indata.copy())

    def _listen_loop(self):
        print("Listening for voice commands...")
        audio_buffer = []
        silence_start = None
        
        while self.is_listening:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
                audio_buffer.append(chunk)
                
                # Check for silence in the current chunk
                energy = np.sqrt(np.mean(chunk**2))
                if energy < self.silence_threshold:
                    if silence_start is None:
                        silence_start = time.time()
                else:
                    silence_start = None
                
                # If we have enough audio and detected silence
                if silence_start and (time.time() - silence_start > self.silence_duration):
                    if len(audio_buffer) > 2: # At least 1 second of audio
                        self._process_buffer(audio_buffer)
                    audio_buffer = []
                    silence_start = None
                    
            except queue.Empty:
                continue

    def _process_buffer(self, buffer):
        # Concatenate chunks and normalize
        full_audio = np.concatenate(buffer).flatten().astype(np.float32)
        
        # Transcribe
        segments, info = self.model.transcribe(full_audio, beam_size=1)
        
        text = ""
        for segment in segments:
            text += segment.text
            
        text = text.strip()
        if text:
            print(f"Heard: '{text}'")
            # Filter out very short or junk recognitions
            if len(text) > 3:
                self.query_queue.put(text)

    def start(self):
        self.is_listening = True
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            callback=self._audio_callback
        )
        self.stream.start()
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_listening = False
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()

if __name__ == "__main__":
    # Test script
    listener = VoiceListener()
    listener.start()
    try:
        while True:
            if not listener.query_queue.empty():
                print(f"MAIN TRANSCRIPTION: {listener.query_queue.get()}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        listener.stop()
