import numpy as np
from typing import Dict, List, Optional
import logging
import threading
import queue
import time
import os
import asyncio
from dataclasses import dataclass, field

# Use edge-tts for consistent TTS (same as AudioStreamer)
try:
    import edge_tts
    import pygame
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("Warning: edge-tts/pygame not available. Voice guidance will be disabled.")

# Note: pygame.mixer.init() is now called once in main.py

@dataclass(order=True)
class GuidanceMessage:
    """Voice guidance message"""
    priority: int  # 1=low, 2=medium, 3=high
    timestamp: float
    text: str = field(compare=False)
    category: str = field(compare=False)  # 'navigation', 'obstacle', 'target', 'status'

class VoiceGuidance:
    """Voice guidance system for smart spectacles"""
    
    def __init__(self, voice_rate: int = 150, voice_volume: float = 0.9):
        """
        Initialize voice guidance system
        
        Args:
            voice_rate: Speech rate (words per minute) - not used with edge-tts
            voice_volume: Voice volume (0.0 to 1.0)
        """
        # Setup logging first
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        self.voice_rate = voice_rate
        self.voice_volume = voice_volume
        self.enabled = True
        
        # Message queue for voice output
        self.message_queue = queue.PriorityQueue()
        self.is_speaking = False
        
        # TTS engine (edge-tts based)
        self.tts_available = TTS_AVAILABLE
        if TTS_AVAILABLE:
            self.tts_available = True
            # Note: mixer is initialized in main.py
        
        # Voice guidance thread
        self.guidance_thread = None
        self.stop_thread = False
        self._start_guidance_thread()
        
        # Message history to avoid repetition
        self.recent_messages = []
        self.message_cooldown = 3.0  # Seconds between similar messages
        
    def _init_tts_engine(self):
        """Initialize text-to-speech engine - now using edge-tts"""
        pass  # Initialization done in __init__
    
    def _start_guidance_thread(self):
        """Start the voice guidance thread"""
        self.guidance_thread = threading.Thread(target=self._guidance_worker, daemon=True)
        self.guidance_thread.start()
        
    def _guidance_worker(self):
        """Worker thread for voice guidance"""
        while not self.stop_thread:
            try:
                # Get message from queue (blocks until available)
                priority, timestamp, message = self.message_queue.get(timeout=1.0)
                
                if self.enabled and not self.is_speaking:
                    self._speak_message(message)
                    
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error in guidance worker: {e}")
    
    def _speak_message(self, message: GuidanceMessage):
        """Speak a guidance message using edge-tts"""
        if not self.tts_available or not self.enabled:
            # Fallback: print message
            print(f"[VOICE] {message.text}")
            return
            
        try:
            self.is_speaking = True
            self.logger.info(f"Speaking: {message.text}")
            
            # Run edge-tts synchronously
            async def _speak():
                timestamp = int(time.time() * 1000)
                filename = f"nav_speech_{timestamp}.mp3"
                try:
                    communicate = edge_tts.Communicate(message.text, "en-US-AvaNeural")
                    await communicate.save(filename)
                    
                    pygame.mixer.music.load(filename)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        await asyncio.sleep(0.1)
                    pygame.mixer.music.unload()
                finally:
                    try: os.remove(filename)
                    except: pass
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_speak())
            finally:
                loop.close()
            
        except Exception as e:
            self.logger.error(f"TTS error: {e}")
            print(f"[VOICE] {message.text}")  # Fallback
            
        finally:
            self.is_speaking = False
    
    def announce_navigation(self, instruction: Dict[str, any]):
        """
        Announce navigation instruction
        
        Args:
            instruction: Navigation instruction dictionary
        """
        if not instruction or not instruction.get('instruction'):
            return
            
        # Create guidance message
        text = instruction['instruction']
        
        message = GuidanceMessage(
            text=text,
            priority=2,  # Medium priority
            timestamp=time.time(),
            category='navigation'
        )
        
        self._queue_message(message)
    
    def get_clock_direction(self, relative_x: float) -> int:
        """
        Convert relative x position (-1 to 1) to clock face hour (9 to 3)
        """
        if relative_x <= -0.8: return 9
        if relative_x <= -0.5: return 10
        if relative_x <= -0.2: return 11
        if relative_x <= 0.2: return 12
        if relative_x <= 0.5: return 1
        if relative_x <= 0.8: return 2
        return 3

    def announce_directional_guidance(self, direction: str, distance: float, target: str, relative_x: Optional[float] = None):
        """
        Announce specific directional guidance with clock face support
        """
        clock_time = ""
        if relative_x is not None:
            hour = self.get_clock_direction(relative_x)
            clock_time = f" at {hour} o'clock"

        # Convert distance to steps (approx 0.7m per step)
        steps = int(distance / 0.7)
        steps_text = f"{steps} steps" if steps > 1 else "a step"

        if distance < 1.0:
            text = f"The {target} is right in front of you{clock_time}. Just {steps_text} ahead."
        elif distance < 3.0:
            text = f"{target}{clock_time}, about {steps_text} away. Move {direction}."
        else:
            text = f"{target} is further ahead{clock_time}, approximately {distance:.1f} meters."
        
        message = GuidanceMessage(
            text=text,
            priority=2,
            timestamp=time.time(),
            category='navigation'
        )
        
        self._queue_message(message)
    
    def announce_obstacle(self, obstacle_type: str, direction: str, distance: float):
        """
        Announce obstacle detection
        
        Args:
            obstacle_type: Type of obstacle
            direction: Direction of obstacle (left, right, ahead)
            distance: Distance to obstacle in meters
        """
        if distance < 0.5:
            urgency = "immediately"
            priority = 3  # High priority
        elif distance < 1.5:
            urgency = "soon"
            priority = 2  # Medium priority
        else:
            urgency = ""
            priority = 1  # Low priority
        
        if urgency:
            text = f"Caution! {obstacle_type} {urgency} to your {direction}"
        else:
            text = f"{obstacle_type} detected to your {direction}"
        
        message = GuidanceMessage(
            text=text,
            priority=priority,
            timestamp=time.time(),
            category='obstacle'
        )
        
        self._queue_message(message)
    
    def announce_target_found(self, target_name: str, direction: str, distance: float):
        """
        Announce target object found
        
        Args:
            target_name: Name of target object
            direction: Direction to target
            distance: Distance to target
        """
        if distance < 1.0:
            text = f"{target_name} found! It's very close, {direction}"
        elif distance < 3.0:
            text = f"{target_name} found {direction}, about {distance:.1f} meters away"
        else:
            text = f"{target_name} detected in the distance, {direction}"
        
        message = GuidanceMessage(
            text=text,
            priority=2,
            timestamp=time.time(),
            category='target'
        )
        
        self._queue_message(message)
    
    def announce_status(self, status_text: str, priority: int = 1):
        """
        Announce system status
        
        Args:
            status_text: Status message
            priority: Message priority (1-3)
        """
        message = GuidanceMessage(
            text=status_text,
            priority=priority,
            timestamp=time.time(),
            category='status'
        )
        
        self._queue_message(message)
    
    def _queue_message(self, message: GuidanceMessage):
        """
        Queue a message for voice output
        
        Args:
            message: Guidance message to queue
        """
        # Check for recent similar messages to avoid repetition
        if self._is_recent_duplicate(message):
            return
            
        # Add to recent messages
        self.recent_messages.append((message.text, message.timestamp))
        
        # Clean old messages
        current_time = time.time()
        self.recent_messages = [
            (text, ts) for text, ts in self.recent_messages
            if current_time - ts < self.message_cooldown * 2
        ]
        
        # Queue message (priority queue uses negative priority for correct ordering)
        self.message_queue.put((-message.priority, message.timestamp, message))
        
    def _is_recent_duplicate(self, message: GuidanceMessage) -> bool:
        """
        Check if message is a recent duplicate
        
        Args:
            message: Message to check
            
        Returns:
            True if message is a recent duplicate
        """
        current_time = time.time()
        
        for recent_text, recent_time in self.recent_messages:
            if (current_time - recent_time < self.message_cooldown and
                self._messages_similar(message.text, recent_text)):
                return True
                
        return False
    
    def _messages_similar(self, text1: str, text2: str) -> bool:
        """
        Check if two messages are similar
        
        Args:
            text1: First message
            text2: Second message
            
        Returns:
            True if messages are similar
        """
        # Simple similarity check - could be improved with fuzzy matching
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        # Calculate Jaccard similarity
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        if union == 0:
            return False
            
        similarity = intersection / union
        return similarity > 0.6  # 60% similarity threshold
    
    def set_voice_properties(self, rate: Optional[int] = None, 
                           volume: Optional[float] = None):
        """
        Update voice properties
        
        Args:
            rate: Speech rate (words per minute)
            volume: Voice volume (0.0 to 1.0)
        """
        if self.tts_available:
            if rate is not None:
                self.voice_rate = rate
                # Note: edge-tts rate control is done per-call, not globally here
                
            if volume is not None:
                self.voice_volume = volume
                try:
                    pygame.mixer.music.set_volume(volume)
                except:
                    pass
    
    def enable_voice(self):
        """Enable voice guidance"""
        self.enabled = True
        self.announce_status("Voice guidance enabled", priority=1)
    
    def disable_voice(self):
        """Disable voice guidance"""
        self.announce_status("Voice guidance disabled", priority=1)
        time.sleep(2)  # Allow message to be spoken
        self.enabled = False
    
    def clear_queue(self):
        """Clear all queued messages"""
        while not self.message_queue.empty():
            try:
                self.message_queue.get_nowait()
            except queue.Empty:
                break
    
    def get_direction_text(self, direction_vector: np.ndarray) -> str:
        """
        Convert direction vector to text description
        
        Args:
            direction_vector: 3D direction vector
            
        Returns:
            Text description of direction
        """
        # Normalize vector
        if np.linalg.norm(direction_vector) == 0:
            return "ahead"
            
        direction_vector = direction_vector / np.linalg.norm(direction_vector)
        
        # Extract components (assuming: x=right, y=up, z=forward)
        right_component = direction_vector[0]
        forward_component = direction_vector[2]
        
        # Determine primary direction
        if abs(forward_component) > abs(right_component):
            if forward_component > 0.5:
                return "ahead"
            elif forward_component < -0.5:
                return "behind"
            else:
                return "to your side"
        else:
            if right_component > 0.3:
                return "to your right"
            elif right_component < -0.3:
                return "to your left"
            else:
                return "ahead"
    
    def shutdown(self):
        """Shutdown voice guidance system"""
        self.stop_thread = True
        if self.guidance_thread:
            self.guidance_thread.join(timeout=2.0)
        
        if self.tts_available:
            try:
                pygame.mixer.quit()
            except:
                pass
        
        self.logger.info("Voice guidance system shutdown")