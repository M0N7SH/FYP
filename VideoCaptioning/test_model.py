import os
os.environ["HF_HOME"] = "d:/huggingface_cache"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

try:
    model_id = "vikhyatk/moondream2"
    
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True, 
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    model.eval()
    print("Model loaded.")

    # Create a simple red image
    image = Image.new('RGB', (224, 224), color='red')
    
    print("Testing inference...")
    # Latest Moondream2 API uses .query() or .answer_question()
    answer = model.answer_question(model.encode_image(image), "What is the main color in this image?", tokenizer)
    print(f"Model Answer: {answer}")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error: {e}")
