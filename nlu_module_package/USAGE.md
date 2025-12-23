# Usage Guide

## Installation

### Quick Install

```bash
# Clone/download the module
cd nlu-module

# Run quick start (Linux/Mac)
chmod +x quick_start.sh
./quick_start.sh

# Or Windows
quick_start.bat
```

### Manual Install

```bash
# Install dependencies
pip install -r requirements.txt

# Generate dataset
python scripts/generate_dataset.py

# (Optional) Train model
python scripts/train_model.py
```

## Basic Usage

### Command Line

```bash
# Single command
python inference.py "find the red bottle"

# Output:
# {
#   "object": "bottle",
#   "attributes": ["red"]
# }
```

### Python API

```python
from inference import extract_object_attributes

# Extract from text
result = extract_object_attributes("find the red bottle")
print(result)
# {'object': 'bottle', 'attributes': ['red']}

# Access fields
object_name = result['object']
attributes = result['attributes']

print(f"Looking for: {object_name}")
print(f"With attributes: {', '.join(attributes)}")
```

### REST API

```bash
# Start server
python api_server.py

# In another terminal, test it
curl -X POST http://localhost:5000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"find the red bottle"}'

# Response:
# {"object":"bottle","attributes":["red"]}
```

## Examples

### Example 1: Simple Object Detection

```python
from inference import extract_object_attributes

commands = [
    "find the bottle",
    "locate the cup",
    "show me the table"
]

for cmd in commands:
    result = extract_object_attributes(cmd)
    print(f"{cmd} → {result['object']}")
```

### Example 2: Attribute Extraction

```python
from inference import extract_object_attributes

# Single attribute
result = extract_object_attributes("find the red bottle")
print(result)  # {'object': 'bottle', 'attributes': ['red']}

# Multiple attributes
result = extract_object_attributes("locate the small wooden table")
print(result)  # {'object': 'table', 'attributes': ['small', 'wooden']}

# Complex attributes
result = extract_object_attributes("show me the large blue plastic container")
print(result)  # {'object': 'container', 'attributes': ['large', 'blue', 'plastic']}
```

### Example 3: Location-based Commands

```python
from inference import extract_object_attributes

commands = [
    "find the cup on the table",
    "show me the bottle near the door",
    "locate the book on the left"
]

for cmd in commands:
    result = extract_object_attributes(cmd)
    print(f"Object: {result['object']}")
    print(f"Attributes: {result['attributes']}")
    print()
```

### Example 4: Voice Command Integration

```python
import speech_recognition as sr
from inference import extract_object_attributes

# Initialize recognizer
recognizer = sr.Recognizer()

# Listen to microphone
with sr.Microphone() as source:
    print("Say a command...")
    audio = recognizer.listen(source)

# Convert to text
try:
    text = recognizer.recognize_google(audio)
    print(f"You said: {text}")
    
    # Extract object and attributes
    result = extract_object_attributes(text)
    print(f"Extracted: {result}")
    
except sr.UnknownValueError:
    print("Could not understand audio")
```

### Example 5: Robot Integration

```python
from inference import extract_object_attributes

class RobotController:
    def find_object(self, object_type, attributes):
        """Command robot to find object"""
        print(f"Searching for {object_type}...")
        print(f"Filtering by: {attributes}")
        
        # Your robot control code here
        # e.g., vision system filters by color, size, etc.
        
    def process_command(self, voice_text):
        """Process voice command"""
        result = extract_object_attributes(voice_text)
        
        if result['object']:
            self.find_object(result['object'], result['attributes'])
            return True
        else:
            print("No object detected in command")
            return False

# Usage
robot = RobotController()
robot.process_command("find the red bottle")
```

### Example 6: Batch Processing

```python
from inference import extract_object_attributes

# Process multiple commands
commands = [
    "find the red bottle",
    "locate the small table",
    "show me the blue cup",
    "get the wooden chair",
    "where is the large box"
]

results = []
for cmd in commands:
    result = extract_object_attributes(cmd)
    results.append({
        'command': cmd,
        'object': result['object'],
        'attributes': result['attributes']
    })

# Display results
for r in results:
    print(f"Command: {r['command']}")
    print(f"  Object: {r['object']}")
    print(f"  Attributes: {r['attributes']}")
    print()
```

### Example 7: Web Application

```python
from flask import Flask, render_template, request, jsonify
from inference import extract_object_attributes

app = Flask(__name__)

@app.route('/')
def index():
    return '''
    <html>
        <body>
            <h1>Object Finder</h1>
            <input type="text" id="command" placeholder="Enter command">
            <button onclick="extract()">Extract</button>
            <div id="result"></div>
            
            <script>
            function extract() {
                const text = document.getElementById('command').value;
                fetch('/extract', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text: text})
                })
                .then(r => r.json())
                .then(data => {
                    document.getElementById('result').innerHTML = 
                        `Object: ${data.object}<br>Attributes: ${data.attributes.join(', ')}`;
                });
            }
            </script>
        </body>
    </html>
    '''

@app.route('/extract', methods=['POST'])
def extract():
    text = request.json['text']
    result = extract_object_attributes(text)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
```

## Advanced Usage

### Custom Training Data

```python
# Add custom samples to data/custom_samples.json
import json

custom_data = [
    {
        "text": "find the striped mug",
        "tokens": ["find", "the", "striped", "mug"],
        "labels": ["O", "O", "B-ATTR", "B-OBJ"],
        "object": "mug",
        "attributes": ["striped"]
    }
]

with open("data/custom_samples.json", "w") as f:
    json.dump(custom_data, f, indent=2)

# Merge with training data
with open("data/train.json", "r") as f:
    train_data = json.load(f)

train_data.extend(custom_data)

with open("data/train.json", "w") as f:
    json.dump(train_data, f, indent=2)

# Retrain
# python scripts/train_model.py
```

### Model Evaluation

```bash
# Evaluate on test set
python scripts/evaluate_model.py

# Output:
# Object Accuracy: 0.9234
# Attribute Precision: 0.8876
# Attribute Recall: 0.8654
# Attribute F1: 0.8763
```

### Performance Monitoring

```python
import time
from inference import extract_object_attributes

# Measure inference time
commands = ["find the red bottle"] * 100

start = time.time()
for cmd in commands:
    result = extract_object_attributes(cmd)
end = time.time()

avg_time = (end - start) / len(commands) * 1000
print(f"Average inference time: {avg_time:.2f}ms")
```

## Troubleshooting

### Issue: Model not found

```python
# The module will automatically fall back to rule-based extraction
# To train the model:
# python scripts/train_model.py
```

### Issue: Low accuracy

```python
# Add more training data
# Retrain the model
# Check if objects/attributes are in config.py
```

### Issue: Slow inference

```python
# Use quantized model
# Export to ONNX
# Reduce MAX_LENGTH in config.py
```

## Testing

```bash
# Run unit tests
python tests/test_extraction.py

# Run examples
python examples.py

# Test specific command
python inference.py "your command here"
```

## Next Steps

1. Read `deployment_guide.md` for production deployment
2. Read `ARCHITECTURE.md` for technical details
3. Customize `config.py` for your use case
4. Add custom training data
5. Integrate with your application
