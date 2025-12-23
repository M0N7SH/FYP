#!/usr/bin/env python3
"""
Simplified Voice Guidance System
More reliable TTS without complex threading
"""

import time
import logging
from typing import Optional

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("Warning: pyttsx3 not available. Voice guidance will be disabled.")

class SimpleVoiceGuidance:
    """Simplified voice guidance system with direct TTS calls"""
    
    def __init__(self, voice_rate: int = 150, voice_volume: float = 0.9):
        """
        Initialize simple voice guidance
        
        Args:
            voice_rate: Speech rate (words per minute)
            voice_volume: Voice volume (0.0 to 1.0)
        """
        self.voice_rate = voice_rate
        self.voice_volume = voice_volume
        self.enabled = True
        
        # Setup logging first
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # TTS engine
        self.tts_engine = None
        if TTS_AVAILABLE:
            self._init_tts_engine()
        
        # Message timing
        self.last_message_time = 0
        self.min_interval = 2.0  # Minimum seconds between messages
        
    def _init_tts_engine(self):
        """Initialize text-to-speech engine"""
        try:
            self.tts_engine = pyttsx3.init()
            
            # Set voice properties
            self.tts_engine.setProperty('rate', self.voice_rate)
            self.tts_engine.setProperty('volume', self.voice_volume)
            
            # Try to set a clear voice (prefer Zira)
            voices = self.tts_engine.getProperty('voices')
            if voices:
                for voice in voices:
                    if 'zira' in voice.name.lower():
                        self.tts_engine.setProperty('voice', voice.id)
                        break
                else:
                    # Use first available voice
                    self.tts_engine.setProperty('voice', voices[0].id)
            
            self.logger.info("Simple TTS engine initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize TTS engine: {e}")
            self.tts_engine = None
    
    def speak(self, text: str, force: bool = False):
        """
        Speak text immediately
        
        Args:
            text: Text to speak
            force: Force speaking even if within minimum interval
        """
        if not self.enabled:
            return
            
        current_time = time.time()
        
        # Check timing (unless forced)
        if not force and (current_time - self.last_message_time) < self.min_interval:
            return
        
        if not self.tts_engine:
            # Fallback: print message
            print(f"[VOICE] {text}")
            return
        
        try:
            self.logger.info(f"Speaking: {text}")
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
            self.last_message_time = current_time
            
        except Exception as e:
            self.logger.error(f"TTS error: {e}")
            print(f"[VOICE] {text}")  # Fallback
    
    def announce_directional_guidance(self, direction: str, distance: float, target: str = "person"):
        """
        Announce directional guidance
        
        Args:
            direction: Direction to move
            distance: Distance to target
            target: Target object name
        """
        # Create natural directional instructions
        if distance < 0.8:
            if direction == "straight ahead":
                text = f"Perfect! You're almost at the {target}. Just a few steps forward."
            else:
                text = f"Almost there! Turn {direction.replace('straight ', '')} to reach the {target}."
        elif distance < 1.5:
            if direction == "straight ahead":
                text = f"Keep going straight. The {target} is right in front of you."
            elif "left" in direction:
                text = f"Turn left now to face the {target}."
            elif "right" in direction:
                text = f"Turn right now to face the {target}."
            else:
                text = f"Move {direction} to approach the {target}."
        elif distance < 3.0:
            if direction == "straight ahead":
                text = f"Walk forward towards the {target}."
            elif "far left" in direction:
                text = f"Turn around to your left. The {target} is behind you."
            elif "far right" in direction:
                text = f"Turn around to your right. The {target} is behind you."
            elif "left" in direction:
                text = f"Turn left and walk towards the {target}."
            elif "right" in direction:
                text = f"Turn right and walk towards the {target}."
            else:
                text = f"Head {direction} to reach the {target}."
        else:
            text = f"The {target} is {direction}. Turn and walk in that direction."
        
        self.speak(text)
    
    def announce_status(self, status_text: str, force: bool = False):
        """
        Announce system status
        
        Args:
            status_text: Status message
            force: Force announcement even within minimum interval
        """
        self.speak(status_text, force=force)
    
    def announce_target_found(self, target_name: str, direction: str, distance: float):
        """
        Announce target found
        
        Args:
            target_name: Name of target
            direction: Direction to target
            distance: Distance to target
        """
        if distance < 1.0:
            text = f"{target_name} found! It's very close, {direction}"
        elif distance < 3.0:
            text = f"{target_name} found {direction}, about {distance:.1f} meters away"
        else:
            text = f"{target_name} detected in the distance, {direction}"
        
        self.speak(text, force=True)  # Always announce target found
    
    def announce_search_guidance(self):
        """Announce search guidance when no target is found"""
        text = "I don't see anyone. Please move the camera to look around."
        self.speak(text)
    
    def enable_voice(self):
        """Enable voice guidance"""
        self.enabled = True
        self.speak("Voice guidance enabled", force=True)
    
    def disable_voice(self):
        """Disable voice guidance"""
        self.speak("Voice guidance disabled", force=True)
        time.sleep(2)  # Allow message to complete
        self.enabled = False
    
    def set_voice_properties(self, rate: Optional[int] = None, volume: Optional[float] = None):
        """
        Update voice properties
        
        Args:
            rate: Speech rate (words per minute)
            volume: Voice volume (0.0 to 1.0)
        """
        if self.tts_engine:
            if rate is not None:
                self.voice_rate = rate
                self.tts_engine.setProperty('rate', rate)
                
            if volume is not None:
                self.voice_volume = volume
                self.tts_engine.setProperty('volume', volume)
    
    def shutdown(self):
        """Shutdown voice guidance system"""
        if self.tts_engine:
            try:
                self.tts_engine.stop()
            except:
                pass
        
        self.logger.info("Simple voice guidance system shutdown")