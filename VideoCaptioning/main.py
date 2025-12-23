import os
os.environ["HF_HOME"] = "d:/huggingface_cache"
from video_engine import VideoEngine
from audio_streamer import AudioStreamer
from voice_listener import VoiceListener
import threading
import time

def main():
    # Set your API key here or via environment variable
    # os.environ["DEEPGRAM_API_KEY"] = "YOUR_API_KEY"
    
    video_engine = VideoEngine()
    audio_streamer = AudioStreamer()
    voice_listener = VoiceListener()

    def caption_bridge():
        print("System is ready. Waiting for voice commands...")
        while True:
            # 1. Check for new voice commands
            if not voice_listener.query_queue.empty():
                user_prompt = voice_listener.query_queue.get()
                print(f"User asked: {user_prompt}")
                # Pass directly to video engine for processing
                video_engine.query_queue.put(user_prompt)

            # 2. Check for processed answers from the model
            is_playing = audio_streamer.is_playing()
            if not video_engine.caption_queue.empty() and not is_playing:
                caption = video_engine.caption_queue.get()
                print(f"Speaking Answer: {caption}")
                audio_streamer.queue_text(caption)
            
            time.sleep(0.1)

    # Start components
    voice_listener.start()
    bridge_thread = threading.Thread(target=caption_bridge, daemon=True)
    bridge_thread.start()

    print("--- Real-Time Video Captioning System ---")
    print("Initializing components...")
    
    try:
        # Start the video engine (this will block until 'q' is pressed)
        video_engine.start_capture()
    except KeyboardInterrupt:
        pass
    finally:
        print("Shutting down...")
        voice_listener.stop()
        audio_streamer.stop()

if __name__ == "__main__":
    main()
