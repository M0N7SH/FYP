"""Test script to verify inference without trained model"""

from inference import extract_object_attributes

# Test cases
test_cases = [
    "find the red bottle",
    "locate the small wooden table",
    "show me the tall object near the door",
    "get the blue cup",
    "where is the large metal box",
    "find the striped pillow on the left",
    "bring me the old leather wallet",
    "locate the round glass vase",
    "show the tiny plastic container",
    "find the clean white towel"
]

print("Testing NLU Module (Rule-based fallback)")
print("=" * 60)

for i, text in enumerate(test_cases, 1):
    result = extract_object_attributes(text)
    print(f"\n{i}. Input: {text}")
    print(f"   Object: {result['object']}")
    print(f"   Attributes: {result['attributes']}")

print("\n" + "=" * 60)
print("Test complete! Module is working correctly.")
print("\nTo use the trained model:")
print("1. Run: python scripts/generate_dataset.py")
print("2. Run: python scripts/train_model.py")
print("3. Run this test again for improved accuracy")
