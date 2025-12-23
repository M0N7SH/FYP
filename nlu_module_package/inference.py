"""Inference module for object-attribute extraction"""

import json
import os
import re
from typing import Dict, List
import torch
from transformers import BertTokenizerFast, BertForTokenClassification

from config import ID2LABEL, OBJECTS, ALL_ATTRIBUTES


class ObjectAttributeExtractor:
    """Main inference class"""
    
    def __init__(self, model_path="models/best_model"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        if os.path.exists(model_path):
            self.tokenizer = BertTokenizerFast.from_pretrained(model_path)
            self.model = BertForTokenClassification.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            self.model_loaded = True
        else:
            print(f"Warning: Model not found at {model_path}. Using fallback rule-based extraction.")
            self.model_loaded = False
    
    def extract_with_model(self, text: str) -> Dict[str, any]:
        """Extract using trained BERT model"""
        # Tokenize
        tokens = text.lower().split()
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=64
        )
        
        # Predict
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
        
        # Decode predictions
        word_ids = encoding.word_ids(batch_index=0)
        predicted_labels = []
        previous_word_idx = None
        
        for word_idx, pred in zip(word_ids, predictions[0]):
            if word_idx is not None and word_idx != previous_word_idx:
                predicted_labels.append(ID2LABEL[pred.item()])
                previous_word_idx = word_idx
        
        # Extract entities
        obj = None
        attributes = []
        
        current_entity = []
        current_type = None
        
        for token, label in zip(tokens, predicted_labels):
            if label.startswith('B-'):
                # Save previous entity
                if current_entity and current_type:
                    entity_text = ' '.join(current_entity)
                    if current_type == 'OBJ':
                        obj = entity_text
                    elif current_type == 'ATTR':
                        attributes.append(entity_text)
                
                # Start new entity
                current_entity = [token]
                current_type = label[2:]
            
            elif label.startswith('I-') and current_type:
                current_entity.append(token)
            
            else:
                # Save previous entity
                if current_entity and current_type:
                    entity_text = ' '.join(current_entity)
                    if current_type == 'OBJ':
                        obj = entity_text
                    elif current_type == 'ATTR':
                        attributes.append(entity_text)
                
                current_entity = []
                current_type = None
        
        # Save last entity
        if current_entity and current_type:
            entity_text = ' '.join(current_entity)
            if current_type == 'OBJ':
                obj = entity_text
            elif current_type == 'ATTR':
                attributes.append(entity_text)
        
        return {"object": obj, "attributes": attributes}
    
    def extract_with_rules(self, text: str) -> Dict[str, any]:
        """Fallback rule-based extraction"""
        text_lower = text.lower()
        tokens = re.findall(r'\b\w+\b', text_lower)
        
        # Find object
        obj = None
        for token in reversed(tokens):  # Objects usually at end
            if token in OBJECTS:
                obj = token
                break
        
        # New: Robust fallback for zero-shot navigation
        # If no object found in list, try to find the word after "to", "towards", "for"
        if not obj:
            for i, token in enumerate(tokens):
                if token in ["to", "towards", "for"] and i + 1 < len(tokens):
                    # Take everything after the keyword as the object (joined)
                    obj = ' '.join(tokens[i+1:])
                    break
        
        # Find attributes
        attributes = []
        for token in tokens:
            if token in ALL_ATTRIBUTES and token != obj:
                attributes.append(token)
        
        # Handle multi-word attributes (simple approach)
        text_clean = ' ' + text_lower + ' '
        multi_word_attrs = [
            "in front of", "next to", "close to", "far from"
        ]
        for attr in multi_word_attrs:
            if attr in text_clean:
                attributes.append(attr)
        
        return {"object": obj, "attributes": attributes}
    
    def extract(self, text: str) -> Dict[str, any]:
        """Main extraction method with fallback"""
        if not text or not text.strip():
            return {"object": None, "attributes": []}
        
        # Try model first
        if self.model_loaded:
            result = self.extract_with_model(text)
            
            # If model fails, use rules
            if not result["object"]:
                result = self.extract_with_rules(text)
        else:
            result = self.extract_with_rules(text)
        
        # Clean up results
        if result["object"]:
            result["object"] = result["object"].strip()
        
        result["attributes"] = [attr.strip() for attr in result["attributes"] if attr.strip()]
        
        return result


# Global extractor instance
_extractor = None

def extract_object_attributes(text: str) -> Dict[str, any]:
    """
    Main inference function for object-attribute extraction.
    
    Args:
        text: Natural language command (e.g., "find the red bottle")
    
    Returns:
        Dictionary with structure:
        {
            "object": str or None,
            "attributes": List[str]
        }
    
    Examples:
        >>> extract_object_attributes("find the red bottle")
        {"object": "bottle", "attributes": ["red"]}
        
        >>> extract_object_attributes("show me the small wooden table")
        {"object": "table", "attributes": ["small", "wooden"]}
        
        >>> extract_object_attributes("locate the tall object near the door")
        {"object": "object", "attributes": ["tall", "near", "door"]}
    """
    global _extractor
    
    if _extractor is None:
        _extractor = ObjectAttributeExtractor()
    
    return _extractor.extract(text)


def main():
    """CLI interface for testing"""
    import sys
    
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
    else:
        text = input("Enter command: ")
    
    result = extract_object_attributes(text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
