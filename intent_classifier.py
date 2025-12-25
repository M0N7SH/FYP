# import fasttext

# # Train supervised FastText model
# model = fasttext.train_supervised(
#     input="E:\\FYP\\train_intent.txt",  # path to your dataset
#     epoch=25,                   # number of training epochs
#     lr=0.5,                     # learning rate
#     wordNgrams=2,               # use word n-grams (helps with short commands)
#     # verbose=2
# )

# # Save the trained model
# model.save_model("intent_classifier.ftz")

# print("Training completed and model saved as intent_classifier.ftz")

import fasttext

# Load the trained FastText model once
model = fasttext.load_model(r"D:\College\FYP\FYP\intent_classifier.ftz")

def get_intent(command_text):
    """
    Returns the intent of a command: 'shopping', 'object_detection', or 'navigation'.
    Shopping is detected by keywords; other intents are predicted by FastText.
    """
    command_text = command_text.lower()
    
    # Step 1: Check for shopping keywords
    shopping_keywords = ["shopping", "buy", "purchase", "get", "order"]
    if any(word in command_text for word in shopping_keywords):
        return "shopping"
    
    # Step 2: Check for navigation keywords
    nav_keywords = ["navigate", "lead me", "take me", "guide me", "go to", "path to", "way to", "lead"]
    if any(word in command_text for word in nav_keywords):
        return "navigation"
    
    # Step 3: Check for exit/stop keywords
    exit_keywords = ["thank you", "thanks", "stop", "exit", "quit", "done", "shut down", "go idle"]
    if any(word in command_text for word in exit_keywords):
        return "exit"
    
    # Step 4: Predict intent using FastText for other classes
    intent_label = model.predict(command_text)[0][0]
    intent = intent_label.replace("__label__", "")
    return intent

# --------------------
# Example usage
# --------------------
if __name__ == "__main__":
    final_command = "Take me to the kitchen"  # replace with actual Vosk command
    predicted_intent = get_intent(final_command)
    print("Predicted intent:", predicted_intent)

