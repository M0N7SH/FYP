"""Simple pipeline test without wake word detection"""
import sys
import os

# Add NLU module to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'nlu_module_package'))

from intent_classifier import get_intent
from nlu_module_package.inference import extract_object_attributes

def test_pipeline(command):
    """Test the complete pipeline with a text command"""
    print(f"\n{'='*60}")
    print(f"Command: '{command}'")
    print(f"{'='*60}")
    
    # Step 1: Intent Classification
    intent = get_intent(command)
    print(f"\n[Step 1] Intent: {intent}")
    
    # Step 2: Process based on intent
    if intent == "object_detection":
        print("\n[Step 2] Object Attribute Extraction")
        result = extract_object_attributes(command)
        print(f"  → Object: {result['object']}")
        print(f"  → Attributes: {result['attributes']}")
        return {"intent": intent, "extraction": result}
    
    elif intent == "navigation":
        print("\n[Step 2] Navigation Mode")
        return {"intent": intent}
    
    elif intent == "shopping":
        print("\n[Step 2] Shopping Mode")
        return {"intent": intent}
    
    return {"intent": "unknown"}

if __name__ == "__main__":
    # Test cases
    test_commands = [
        "find the red bottle",
        "show me the small wooden table",
        "take me to the kitchen",
        "buy some apples"
    ]
    
    print("\n" + "="*60)
    print("TESTING PIPELINE (WITHOUT WAKE WORD)")
    print("="*60)
    
    for cmd in test_commands:
        test_pipeline(cmd)
    
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("Enter commands to test (type 'quit' to exit)\n")
    
    while True:
        try:
            user_input = input("\nEnter command: ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if user_input:
                test_pipeline(user_input)
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
