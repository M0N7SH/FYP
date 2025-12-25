"""
Whisper-based Speech Recognition for Smart Spectacles
Replaces Vosk/Porcupine with OpenAI Whisper for wake word detection and command transcription.
"""

import whisper
import sounddevice as sd
import numpy as np
import time
import torch

class WhisperListener:
    """
    Whisper-based speech recognition with wake word detection.
    Uses OpenAI Whisper for both wake word and command transcription.
    """
    
    def __init__(self, model_size: str = "base", wake_word: str = "computer"):
        """
        Initialize Whisper listener.
        
        Args:
            model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
            wake_word: Wake word to listen for (default: 'computer')
        """
        print(f"Loading Whisper model ({model_size})...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = whisper.load_model(model_size, device=self.device)
        print(f"Whisper model loaded on {self.device}")
        
        self.wake_word = wake_word.lower()
        self.sample_rate = 16000
        self.wake_word_duration = 2.0  # seconds to listen for wake word
        self.command_duration = 5.0   # seconds to listen for command
        
    def _record_audio(self, duration: float) -> np.ndarray:
        """Record audio from microphone."""
        print(f"Recording for {duration}s...")
        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        return audio.flatten()
    
    def _transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio using Whisper (in-memory, no ffmpeg needed)."""
        try:
            # Ensure audio is float32 and correct sample rate
            audio = audio.astype(np.float32)
            
            # Pad/trim to 30 seconds as expected by Whisper
            audio = whisper.pad_or_trim(audio)
            
            # Create mel spectrogram
            mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels).to(self.device)
            
            # Decode
            options = whisper.DecodingOptions(language="en", fp16=(self.device == "cuda"))
            result = whisper.decode(self.model, mel, options)
            
            return result.text.strip().lower()
        except Exception as e:
            print(f"Transcription error: {e}")
            return ""
    
    def listen_for_wake_word(self) -> bool:
        """
        Listen for the wake word.
        
        Returns:
            True if wake word detected, False otherwise.
        """
        audio = self._record_audio(self.wake_word_duration)
        text = self._transcribe(audio)
        
        if self.wake_word in text:
            print(f"Wake word detected in: '{text}'")
            return True
        return False
    
    def transcribe_command(self) -> str:
        """
        Record and transcribe a voice command.
        
        Returns:
            Transcribed text.
        """
        print("Listening for command...")
        audio = self._record_audio(self.command_duration)
        text = self._transcribe(audio)
        print(f"Transcribed: {text}")
        return text
    
    def get_command(self) -> str:
        """
        Main method: Listen for wake word, then transcribe command.
        This is the drop-in replacement for the old get_command() function.
        
        Returns:
            Transcribed command text, or empty string if no wake word detected.
        """
        print(f"\nListening for wake word '{self.wake_word}'...")
        
        # Continuous listening for wake word
        if self.listen_for_wake_word():
            print("Wake word detected! Listening for command...")
            command = self.transcribe_command()
            if command:
                print(f"Recognized command: {command}")
                return command
        
        return ""


# Singleton instance for easy import
_listener = None

def get_listener(model_size: str = "base") -> WhisperListener:
    """Get or create the singleton WhisperListener instance."""
    global _listener
    if _listener is None:
        _listener = WhisperListener(model_size=model_size)
    return _listener

def get_command(wake_word: str = "computer") -> str:
    """
    Drop-in replacement for the old Wakeup.get_command() function.
    Uses Whisper for both wake word detection and command transcription.
    """
    listener = get_listener()
    return listener.get_command()


if __name__ == "__main__":
    # Test the listener
    listener = WhisperListener(model_size="base")
    while True:
        command = listener.get_command()
        if command:
            print(f"Final command: {command}")
