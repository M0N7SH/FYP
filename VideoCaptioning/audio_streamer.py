import os
import threading
from queue import Queue
import time
import pygame
import asyncio
import edge_tts

class AudioStreamer:
    def __init__(self):
        pygame.mixer.init()
        self.audio_queue = Queue()
        self.is_running = True
        self.playback_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.playback_thread.start()
        print("Audio Streamer initialized (using edge-tts).")

    def _worker_loop(self):
        # We need a separate event loop for async edge-tts
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        while self.is_running:
            if not self.audio_queue.empty():
                text = self.audio_queue.get()
                loop.run_until_complete(self._speak_async(text))
            time.sleep(0.01) # Faster polling for new audio text

    async def _speak_async(self, text):
        try:
            # Use a unique filename to avoid locks
            timestamp = int(time.time() * 1000)
            filename = f"speech_{timestamp}.mp3"
            
            communicate = edge_tts.Communicate(text, "en-US-AvaNeural")
            await communicate.save(filename)
            
            # Play the generated audio
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.1)
            
            # Unload and cleanup
            pygame.mixer.music.unload()
            try: os.remove(filename)
            except: pass
                
        except Exception as e:
            print(f"Error in TTS: {e}")

    def is_playing(self):
        try:
            return pygame.mixer.music.get_busy()
        except:
            return False

    def queue_text(self, text):
        # Optional: could clear queue here if we only want the absolute latest
        self.audio_queue.put(text)
    
    def speak_now(self, text):
        """Synchronously speak text immediately (for quick responses like wake word ack)"""
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self._speak_async(text))
        finally:
            loop.close()

    def stop(self):
        self.is_running = False
        pygame.mixer.quit()

if __name__ == "__main__":
    # Test
    streamer = AudioStreamer()
    streamer.queue_text("Hello, this is a test of the real-time audio description system.")
    time.sleep(5)
