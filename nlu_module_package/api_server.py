"""REST API server for NLU module"""

from flask import Flask, request, jsonify
from inference import extract_object_attributes
import logging

app = Flask(__name__)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "nlu-module"})

@app.route('/extract', methods=['POST'])
def extract():
    """
    Extract object and attributes from text
    
    Request body:
    {
        "text": "find the red bottle"
    }
    
    Response:
    {
        "object": "bottle",
        "attributes": ["red"]
    }
    """
    try:
        data = request.json
        
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' field"}), 400
        
        text = data['text']
        
        if not text or not text.strip():
            return jsonify({"error": "Empty text"}), 400
        
        logging.info(f"Processing: {text}")
        result = extract_object_attributes(text)
        logging.info(f"Result: {result}")
        
        return jsonify(result)
    
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/batch', methods=['POST'])
def batch_extract():
    """
    Batch extraction
    
    Request body:
    {
        "texts": ["find the red bottle", "show me the blue cup"]
    }
    
    Response:
    {
        "results": [
            {"object": "bottle", "attributes": ["red"]},
            {"object": "cup", "attributes": ["blue"]}
        ]
    }
    """
    try:
        data = request.json
        
        if not data or 'texts' not in data:
            return jsonify({"error": "Missing 'texts' field"}), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({"error": "'texts' must be a list"}), 400
        
        results = []
        for text in texts:
            if text and text.strip():
                result = extract_object_attributes(text)
                results.append(result)
            else:
                results.append({"object": None, "attributes": []})
        
        return jsonify({"results": results})
    
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting NLU API Server...")
    print("Endpoints:")
    print("  GET  /health - Health check")
    print("  POST /extract - Single extraction")
    print("  POST /batch - Batch extraction")
    print("\nExample:")
    print('  curl -X POST http://localhost:5000/extract -H "Content-Type: application/json" -d \'{"text":"find the red bottle"}\'')
    
    app.run(host='0.0.0.0', port=5000, debug=False)
