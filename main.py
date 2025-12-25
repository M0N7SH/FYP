# Suppress TensorFlow and oneDNN warnings
import os
import sys
import time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
# Optimization: Enable CUDNN benchmarking for faster GPU kernels
torch.backends.cudnn.benchmark = True

# Optimization: Set High Process Priority for Real-Time Performance
if os.name == 'nt':
    import ctypes
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000080) # HIGH_PRIORITY_CLASS
    except:
        pass

# Set HuggingFace cache to D: drive before any transformers imports
os.environ["HF_HOME"] = "d:/huggingface_cache"
os.environ["HF_HUB_CACHE"] = "d:/huggingface_cache"

# CUDA Warm Start - Initialize GPU before loading models
print("="*50)
print("SMART SPECTACLES - AI NAVIGATION SYSTEM")
print("="*50)
if torch.cuda.is_available():
    torch.cuda.init()
    print(f"✓ CUDA initialized: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠ CUDA not available, using CPU")

# Add NLU module to path (it's in the same directory as main.py)
sys.path.append(os.path.join(os.path.dirname(__file__), 'nlu_module_package'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'SLAM_Module'))

# Use Porcupine for reliable wake word detection + Vosk for command transcription
from Wakeup import get_command
from intent_classifier import get_intent
from nlu_module_package.inference import extract_object_attributes
from SLAM_Module.main import SmartSpectaclesApp
import threading

# Import VideoCaptioning components
sys.path.append(os.path.join(os.path.dirname(__file__), 'VideoCaptioning'))
from VideoCaptioning.video_engine import VideoEngine
from VideoCaptioning.audio_streamer import AudioStreamer

class SystemMode:
    IDLE = "idle"
    CAPTIONING = "captioning"
    NAVIGATING = "navigating"

class SystemState:
    def __init__(self):
        self.mode = SystemMode.IDLE
        self.is_speaking = False

def navigation_loop(app):
    """Run SLAM app in a background thread"""
    app.run()

def caption_bridge(video_engine, audio_streamer, slam_app, state):
    """Bridge between SLAM frames and Captioning model with state awareness"""
    while True:
        # Only process if in CAPTIONING mode
        if state.mode == SystemMode.CAPTIONING:
            video_engine.paused = False
            # 1. Feed the latest frame from SLAM to VideoEngine
            if slam_app.last_frame is not None:
                if video_engine.frame_queue.full():
                    try: video_engine.frame_queue.get_nowait()
                    except: pass
                video_engine.frame_queue.put(slam_app.last_frame.copy())

            # 2. Check for processed answers from the model
            if not video_engine.caption_queue.empty() and not audio_streamer.is_playing():
                caption = video_engine.caption_queue.get()
                print(f"Speaking Answer: {caption}")
                state.is_speaking = True
                audio_streamer.queue_text(caption)
            
            # Check if speaking finished and queue is empty to return to IDLE
            if state.is_speaking and not audio_streamer.is_playing() and video_engine.caption_queue.empty():
                print("Finished speaking. Returning to IDLE.")
                state.is_speaking = False
                state.mode = SystemMode.IDLE
                slam_app.paused = True # Pause SLAM
                slam_app.force_camera = False # Stop camera
        else:
            # Not in captioning mode, pause the engine to save GPU
            video_engine.paused = True
        
        # Optimization: Reduced sleep time for faster thread handoffs
        time.sleep(0.02)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Smart Spectacles AI Assistant')
    parser.add_argument('--stream', action='store_true', help='Use Raspberry Pi camera stream')
    parser.add_argument('--url', help='RPi stream URL (e.g. tcp://192.168.1.100:8888)')
    args = parser.parse_args()

    print("Initializing Smart Spectacles System...")
    # Optimization: Centralize Audio Mixer initialization
    import pygame
    pygame.mixer.init()
    
    # Initialize components
    app = SmartSpectaclesApp("SLAM_Module/src/config/config.yaml")
    
    # Apply network stream overrides
    if args.stream:
        app.config['camera']['use_network_stream'] = True
    if args.url:
        app.config['camera']['stream_url'] = args.url
        app.config['camera']['use_network_stream'] = True

    video_engine = VideoEngine()
    audio_streamer = AudioStreamer()
    state = SystemState()
    
    # Start SLAM in background thread, but keep it paused
    app.paused = True
    nav_thread = threading.Thread(target=navigation_loop, args=(app,), daemon=True)
    nav_thread.start()
    
    # Start VideoEngine processing, but keep it paused
    video_engine.start_processing()
    video_engine.paused = True
    
    # Start Captioning Bridge
    bridge_thread = threading.Thread(
        target=caption_bridge, 
        args=(video_engine, audio_streamer, app, state), 
        daemon=True
    )
    bridge_thread.start()

    # Wait for all cores to be warm
    print("Pre-initializing libraries and models (Warm Start)...")
    
    # Wait for SLAM core (YOLOE and Camera) to be ready
    start_wait = time.time()
    while not getattr(app, 'initialized_core', False):
        if getattr(app, 'initialization_failed', False):
            print(f"\nCRITICAL ERROR: {getattr(app, 'error_message', 'Core initialization failed.')}")
            print("Please check your camera/network connection and try again.")
            sys.exit(1)
            
        if time.time() - start_wait > 60: # 1 minute timeout
            print("Warning: Startup is taking longer than expected...")
            break
        time.sleep(1)
    
    # Clear screen for true IDLE experience
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print("\n" + "="*40)
    print("   SMART SPECTACLES - AI ASSISTANT")
    print("="*40)
    print("Status: IDLE (Wake Word Active)")
    print("Commands: 'Navigate to [object]', 'Describe the scene', etc.")
    print("Listening for wake word 'computer'...")

    while True:
        try:
            # We now allow listening for the wake word even in CAPTIONING/NAVIGATING
            # to support the "Thank you" stop command.
            
            # Show status if returning from another mode
            if state.mode == SystemMode.IDLE:
                 print("\nListening for wake word 'computer'...")

            # Get voice command
            command = get_command()
            if not command:
                continue
                
            print(f"\nRecognized Command: {command}")
            
            # Classify intent
            intent = get_intent(command)
            print(f"Predicted Intent: {intent}")
            
            # Process based on intent
            if intent == "object_detection":
                print(f"\n[Mode: CAPTIONING] Processing scene understanding...")
                state.mode = SystemMode.CAPTIONING
                app.paused = True  # Pause SLAM (resource intensive)
                app.force_camera = True # But keep camera active for frames
                video_engine.query_queue.put(command)
                
            elif intent == "navigation":
                result = extract_object_attributes(command)
                target = result.get('object')
                
                if target:
                    print(f"\n[Mode: NAVIGATING] Target: {target}")
                    state.mode = SystemMode.NAVIGATING
                    app.paused = False # Enable SLAM
                    app.force_camera = False # Normal mode
                    app.nav_system.set_target_object(target)
                else:
                    print("\n[Navigation Mode] No specific target identified.")
                    print("Status: General navigation active.")
                    state.mode = SystemMode.IDLE
                    app.paused = True
                    app.force_camera = False
            
            elif intent == "shopping":
                print("\n[Mode: SHOPPING] Logic not yet implemented.")
                state.mode = SystemMode.IDLE
                
            elif intent == "exit":
                current_mode_name = "captioning" if state.mode == SystemMode.CAPTIONING else "navigation"
                print(f"\n[Exiting {current_mode_name}] Returning to IDLE.")
                
                # Visual Feedback
                state.mode = SystemMode.IDLE
                app.paused = True
                app.force_camera = False
                app.nav_system.clear_target()
                
                # Audio Feedback
                audio_streamer.speak_now(f"You're welcome. Exiting {current_mode_name}.")
                
            else:
                print("\n[Unknown Intent]")
                state.mode = SystemMode.IDLE
                
        except KeyboardInterrupt:
            print("\nShutting down main control...")
            break
        except Exception as e:
            print(f"Error in main loop: {e}")

if __name__ == "__main__":
    import time
    main()


