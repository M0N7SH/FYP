import os
os.environ["HF_HOME"] = "d:/huggingface_cache"
os.environ["HF_HUB_CACHE"] = "d:/huggingface_cache"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import cv2
import threading
import time
from queue import Queue

class VideoEngine:
    def __init__(self, model_id="vikhyatk/moondream2"):
        print(f"Loading model {model_id}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            trust_remote_code=True, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device
        ).eval()
        print("Model loaded successfully.")
        
        self.frame_queue = Queue(maxsize=1)
        self.caption_queue = Queue()
        self.query_queue = Queue() # New: for specific voice questions
        self.is_running = False
        self.paused = False

    def process_frames(self):
        last_caption = ""
        while self.is_running:
            if self.paused:
                time.sleep(0.5)
                continue
                
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                
                # Convert OpenCV frame (BGR) to PIL (RGB) and resize for speed
                # Moondream works well with 378x378 or similar
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                
                # Generate response only if there is a query
                if not self.query_queue.empty():
                    prompt = self.query_queue.get()
                    print(f"Processing Voice Query: {prompt}")
                    
                    with torch.inference_mode():
                        image_embeds = self.model.encode_image(image)
                        caption = self.model.answer_question(image_embeds, prompt, self.tokenizer)
                    
                    # Mark as urgent
                    self.caption_queue.put(f"To your question '{prompt}', the answer is: {caption}")
                
            time.sleep(0.1) # Check more frequently for queries

    def start_processing(self):
        self.is_running = True
        threading.Thread(target=self.process_frames, daemon=True).start()
        print("Video Engine processing thread started.")

    def start_capture(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        self.start_processing()

        print("Starting video capture... Press 'q' to quit.")
        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Display current status on frame
                # cv2.putText(frame, "AI Video Captioning Running", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Real-time Audio Description", frame)
                
                if self.frame_queue.full():
                    try: self.frame_queue.get_nowait()
                    except: pass
                self.frame_queue.put(frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            self.is_running = False
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    engine = VideoEngine()
    engine.start_capture()
