# Setup Guide

## Current Issues & Solutions

### 1. Vosk Model Missing
**Error:** `Exception: Failed to create a model`

**Solution:**
1. Download Vosk model from: https://alphacephei.com/vosk/models
2. Recommended: `vosk-model-small-en-us-0.15` (lightweight, ~40MB)
3. Extract to: `E:\FYP\models\vosk-model-small-en-us-0.15`
4. Update `Wakeup.py` line 47 with correct path

**Quick fix in Wakeup.py:**
```python
def get_command(wake_word="computer", vosk_model_path=r"E:\FYP\models\vosk-model-small-en-us-0.15"):
```

### 2. Picovoice Access Key
**Error:** `PorcupineActivationLimitError`

**Solution:**
1. Go to: https://console.picovoice.ai/
2. Sign in or create account
3. Generate new access key
4. Update `.env` file:
```
PICOVOICE_ACCESS_KEY="your_new_key_here"
```

### 3. FastText Installed ✓
Already installed as `fasttext-wheel`

## Running the Pipeline

### Option 1: Using Jupyter Notebook (Recommended for Testing)
```bash
cd FYP
jupyter notebook main.ipynb
```

### Option 2: Using Python Script
```bash
cd FYP
python main.py
```

### Option 3: Test Without Wake Word
```python
# In Python or Jupyter
from intent_classifier import get_intent
from inference import extract_object_attributes

command = "find the red bottle"
intent = get_intent(command)
print(f"Intent: {intent}")

if intent == "object_detection":
    result = extract_object_attributes(command)
    print(f"Object: {result['object']}")
    print(f"Attributes: {result['attributes']}")
```

## Pipeline Flow

```
Voice Input → Wake Word Detection → Speech Recognition → Intent Classification → Action
                (Porcupine)           (Vosk)              (FastText)
                                                                ↓
                                                    object_detection?
                                                                ↓
                                                    Object Attribute Extraction
                                                            (BERT/Rules)
```

## Testing Individual Components

### Test Intent Classifier Only
```bash
cd FYP
python intent_classifier.py
```

### Test Object Extraction Only
```bash
cd ../nlu_module_package
python inference.py "find the red bottle"
```

## Directory Structure
```
FYP/
├── main.py                    # Complete pipeline
├── main.ipynb                 # Jupyter notebook version
├── Wakeup.py                  # Wake word + speech recognition
├── intent_classifier.py       # Intent classification
├── intent_classifier.ftz      # Trained model
├── .env                       # API keys
└── SETUP_GUIDE.md            # This file

nlu_module_package/
├── inference.py              # Object attribute extraction
├── config.py                 # Configuration
└── models/                   # BERT models (optional)
```

## Quick Start (Without Wake Word)

If you want to skip wake word detection for now:

```python
# test_pipeline.py
import sys
sys.path.append('../nlu_module_package')

from intent_classifier import get_intent
from inference import extract_object_attributes

# Simulate voice command
command = input("Enter command: ")

intent = get_intent(command)
print(f"Intent: {intent}")

if intent == "object_detection":
    result = extract_object_attributes(command)
    print(f"Object: {result['object']}")
    print(f"Attributes: {result['attributes']}")
```
