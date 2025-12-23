"""Example usage of the NLU module"""

from inference import extract_object_attributes

print("=" * 70)
print("NLU MODULE - EXAMPLE USAGE")
print("=" * 70)

# Example 1: Simple command
print("\n1. Simple Command")
print("-" * 70)
text = "find the red bottle"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 2: Multiple attributes
print("\n2. Multiple Attributes")
print("-" * 70)
text = "locate the small wooden table"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 3: Location phrase
print("\n3. Location Phrase")
print("-" * 70)
text = "show me the tall object near the door"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 4: Complex attributes
print("\n4. Complex Attributes")
print("-" * 70)
text = "get the large blue plastic container"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 5: No attributes
print("\n5. No Attributes")
print("-" * 70)
text = "find the bottle"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 6: Pattern and condition
print("\n6. Pattern and Condition")
print("-" * 70)
text = "bring me the old striped pillow"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 7: Material and shape
print("\n7. Material and Shape")
print("-" * 70)
text = "locate the round glass vase"
result = extract_object_attributes(text)
print(f"Input:  {text}")
print(f"Output: {result}")

# Example 8: Size variations
print("\n8. Size Variations")
print("-" * 70)
texts = [
    "find the tiny cup",
    "show the huge table",
    "get the tall lamp"
]
for text in texts:
    result = extract_object_attributes(text)
    print(f"  {text:30s} → {result}")

# Example 9: Color variations
print("\n9. Color Variations")
print("-" * 70)
texts = [
    "find the red bottle",
    "find the blue bottle",
    "find the green bottle",
    "find the black bottle"
]
for text in texts:
    result = extract_object_attributes(text)
    print(f"  {text:30s} → {result}")

# Example 10: Batch processing
print("\n10. Batch Processing")
print("-" * 70)
commands = [
    "find the red bottle",
    "locate the small table",
    "show me the blue cup",
    "get the wooden chair",
    "where is the large box"
]

print("Processing multiple commands:")
for i, cmd in enumerate(commands, 1):
    result = extract_object_attributes(cmd)
    print(f"  {i}. {cmd}")
    print(f"     → Object: {result['object']}, Attributes: {result['attributes']}")

# Example 11: Real-world scenarios
print("\n11. Real-world Scenarios")
print("-" * 70)
scenarios = [
    ("Kitchen", "bring me the clean white plate"),
    ("Living room", "find the remote on the table"),
    ("Bedroom", "get the blue pillow on the left"),
    ("Office", "locate the black laptop charger"),
    ("Bathroom", "show me the small towel")
]

for location, command in scenarios:
    result = extract_object_attributes(command)
    print(f"  {location:15s}: {command}")
    print(f"  {'':15s}  → {result}")

# Example 12: Integration example
print("\n12. Integration Example (Pseudo-code)")
print("-" * 70)
print("""
# Wearable device integration
def process_voice_command(audio):
    # Convert speech to text
    text = speech_to_text(audio)
    
    # Extract object and attributes
    result = extract_object_attributes(text)
    
    # Send to robot
    if result['object']:
        robot.find_object(
            object_type=result['object'],
            attributes=result['attributes']
        )
        return f"Looking for {result['object']}..."
    else:
        return "Could not understand command"
""")

print("\n" + "=" * 70)
print("Examples complete!")
print("=" * 70)
print("\nNext steps:")
print("1. Test with your own commands: python inference.py 'your command'")
print("2. Train the model: python scripts/train_model.py")
print("3. Start API server: python api_server.py")
print("4. Read deployment_guide.md for integration details")
