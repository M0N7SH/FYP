# Project Error Log & Solutions

## Date: November 25, 2025

---

## Error 1: FastText Installation Failed

### Error Message:
```
error: Microsoft Visual C++ 14.0 or greater is required. Get it with "Microsoft C++ Build Tools"
Failed to build fasttext
```

### Root Cause:
- FastText requires compilation from source on Windows
- Missing Microsoft Visual C++ Build Tools

### Solution Applied:
```bash
pip install fasttext-wheel
```

### Status: ✅ RESOLVED
- Installed `fasttext-wheel-0.9.2` (pre-built binary)
- No compilation required

---

## Error 2: Picovoice Activation Limit Error

### Error Message:
```
pvporcupine._porcupine.PorcupineActivationLimitError: Initialization failed:
[0] Picovoice Error (code `00000136`)
[1] Picovoice Error (code `00000136`)
[2] Picovoice Error (code `00000136`)
```

### Root Cause:
- Picovoice free tier monthly usage limit exceeded
- Access key expired or invalid
- Error code `00000136` = Activation/License limit

### Solution:
1. Go to https://console.picovoice.ai/
2. Sign in to account
3. Generate new access key
4. Update `.env` file with new key:
   ```
   PICOVOICE_ACCESS_KEY="your_new_key_here"
   ```

### Status: ⚠️ REQUIRES USER ACTION
- User needs to generate new key from Picovoice console
- Cannot be automated (requires personal account login)

---

## Error 3: Vosk Model Not Found

### Error Message:
```
File "D:\College\FYP\FYP\Wakeup.py", line 57, in get_command
    vosk_model = vosk.Model(vosk_model_path)
Exception: Failed to create a model
```

### Root Cause:
- Vosk model path does not exist: `E:\FYP\models\vosk-model-en-in-0.5`
- Model not downloaded or incorrect path

### Solution:
1. Download Vosk model from: https://alphacephei.com/vosk/models
2. Recommended models:
   - `vosk-model-small-en-us-0.15` (40MB, lightweight)
   - `vosk-model-en-in-0.5` (1.8GB, Indian English)
3. Extract to: `E:\FYP\models\[model-name]`
4. Update `Wakeup.py` line 47:
   ```python
   def get_command(wake_word="computer", vosk_model_path=r"E:\FYP\models\vosk-model-small-en-us-0.15"):
   ```

### Status: ⚠️ REQUIRES USER ACTION
- User needs to download and extract Vosk model
- Update path in code

---

## Error 4: Module Import Error (nlu_module_package)

### Error Message:
```
ModuleNotFoundError: No module named 'config'
```

### Root Cause:
- Incorrect path configuration in imports
- `sys.path.append` pointing to wrong directory
- Original code had: `sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'nlu_module_package'))`
- This went UP one level, but `nlu_module_package` is in the SAME directory

### Solution Applied:
**Fixed in `main.py`:**
```python
# Before (WRONG):
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'nlu_module_package'))

# After (CORRECT):
sys.path.append(os.path.join(os.path.dirname(__file__), 'nlu_module_package'))
```

**Fixed in `main.ipynb`:**
```python
# Before (WRONG):
sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('.'))  # Duplicate!

# After (CORRECT):
sys.path.append(os.path.abspath('nlu_module_package'))
```

### Status: ✅ RESOLVED
- Import paths corrected
- Tested successfully with `test_pipeline_simple.py`

---

## Error 5: Duplicate Path Append in Notebook

### Error Message:
```python
sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('.'))  # Same path twice
```

### Root Cause:
- Copy-paste error in notebook
- Redundant path addition

### Solution Applied:
- Removed duplicate line
- Added correct path to `nlu_module_package`

### Status: ✅ RESOLVED

---

## Summary of Current Status

### ✅ Working Components:
1. FastText installation (fasttext-wheel)
2. Intent classifier (`intent_classifier.py`)
3. Object attribute extraction (`nlu_module_package/inference.py`)
4. Import paths fixed
5. Test pipeline without wake word (`test_pipeline_simple.py`)

### ⚠️ Pending User Actions:
1. **Picovoice Access Key**
   - Generate new key from console.picovoice.ai
   - Update `.env` file

2. **Vosk Model**
   - Download from alphacephei.com/vosk/models
   - Extract to `E:\FYP\models\`
   - Update path in `Wakeup.py`

### 🔧 Workaround Created:
- `test_pipeline_simple.py` - Test complete pipeline without wake word detection
- Allows testing intent classification + object extraction without microphone setup

---

## Testing Results

### Successful Test Run:
```bash
PS D:\College\FYP\FYP> python test_pipeline_simple.py

============================================================
TESTING PIPELINE (WITHOUT WAKE WORD)
============================================================

Command: 'find the red bottle'
[Step 1] Intent: object_detection
[Step 2] Object Attribute Extraction
  → Object: bottle
  → Attributes: ['red']

Command: 'show me the small wooden table'
[Step 1] Intent: object_detection
[Step 2] Object Attribute Extraction
  → Object: table
  → Attributes: ['small', 'wooden']

Command: 'take me to the kitchen'
[Step 1] Intent: navigation
[Step 2] Navigation Mode

Command: 'buy some apples'
[Step 1] Intent: shopping
[Step 2] Shopping Mode
```

### Status: ✅ PIPELINE WORKING
- Intent classification: Working
- Object extraction: Working (rule-based fallback)
- All intents detected correctly

---

## Files Created/Modified

### Created:
1. `FYP/main.ipynb` - Jupyter notebook with complete pipeline
2. `FYP/test_pipeline_simple.py` - Test script without wake word
3. `FYP/SETUP_GUIDE.md` - Setup instructions
4. `FYP/ERROR_LOG.md` - This file

### Modified:
1. `FYP/main.py` - Added object detection integration
2. Import paths corrected in all files

---

## Next Steps

1. **To use wake word detection:**
   - Get new Picovoice key
   - Download Vosk model
   - Run `python main.py`

2. **To test without wake word:**
   - Run `python test_pipeline_simple.py`
   - Or use Jupyter notebook: `jupyter notebook main.ipynb`

3. **To integrate with camera/object detection:**
   - Add camera detection logic in `main.py` where marked with TODO
   - Use extracted object and attributes for vision system

---

## Dependencies Status

| Package | Status | Version | Notes |
|---------|--------|---------|-------|
| fasttext-wheel | ✅ Installed | 0.9.2 | Pre-built binary |
| pybind11 | ✅ Installed | 3.0.1 | Dependency |
| pvporcupine | ✅ Installed | - | Needs valid key |
| vosk | ✅ Installed | - | Needs model download |
| sounddevice | ✅ Installed | - | For audio input |
| transformers | ✅ Installed | - | For BERT model |
| torch | ✅ Installed | - | For inference |

---

## Contact & Resources

- Picovoice Console: https://console.picovoice.ai/
- Vosk Models: https://alphacephei.com/vosk/models
- FastText Wheel: https://pypi.org/project/fasttext-wheel/

---

*Log generated: November 25, 2025*
*Last updated: After fixing import errors*
