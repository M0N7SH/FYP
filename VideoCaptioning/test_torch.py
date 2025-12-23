import torch
import time

start_time = time.time()
print("Importing torch...")
import torch
print(f"Torch imported in {time.time() - start_time:.2f}s")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
