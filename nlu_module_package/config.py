"""Configuration for NLU module"""

# Entity Schema
OBJECTS = [
    "bottle", "cup", "table", "chair", "door", "window", "box", "bag", "book",
    "phone", "laptop", "keys", "wallet", "pen", "paper", "plate", "bowl", "glass",
    "remote", "pillow", "blanket", "lamp", "clock", "picture", "mirror", "plant",
    "vase", "basket", "container", "object", "mug", "notebook", "charger", "cable",
    "mouse", "keyboard", "screen", "monitor", "speaker", "headphones", "watch",
    "phone", "laptop", "keys", "wallet", "pen", "paper", "plate", "bowl", "glass",
    "remote", "pillow", "blanket", "lamp", "clock", "picture", "mirror", "plant",
    "vase", "basket", "container", "object", "mug", "notebook", "charger", "cable",
    "mouse", "keyboard", "screen", "monitor", "speaker", "headphones", "watch",
    "glasses", "hat", "jacket", "shoe", "sock", "towel", "brush", "comb", "scissors",
    "person", "human", "room", "kitchen", "hallway", "bedroom", "living room", "washroom"
]

ATTRIBUTES = {
    "color": [
        "red", "blue", "green", "yellow", "black", "white", "brown", "gray", "grey",
        "orange", "purple", "pink", "silver", "gold", "beige", "tan", "navy",
        "maroon", "cyan", "magenta", "violet", "crimson", "scarlet", "turquoise"
    ],
    "size": [
        "small", "large", "big", "tiny", "huge", "medium", "tall", "short",
        "long", "wide", "narrow", "thick", "thin", "compact", "oversized",
        "miniature", "giant", "petite", "massive"
    ],
    "material": [
        "wooden", "metal", "plastic", "glass", "leather", "fabric", "paper",
        "ceramic", "stone", "steel", "aluminum", "cotton", "wool", "silk",
        "rubber", "cardboard", "wood", "iron", "brass", "copper"
    ],
    "shape": [
        "round", "square", "rectangular", "circular", "oval", "triangular",
        "flat", "curved", "cylindrical", "spherical", "cubic", "conical"
    ],
    "pattern": [
        "striped", "dotted", "checkered", "plain", "patterned", "solid",
        "floral", "geometric", "spotted", "printed"
    ],
    "condition": [
        "new", "old", "broken", "damaged", "clean", "dirty", "worn",
        "fresh", "used", "pristine", "scratched", "cracked"
    ],
    "location": [
        "near", "on", "under", "beside", "behind", "in front of", "next to",
        "left", "right", "top", "bottom", "above", "below", "inside", "outside",
        "by", "against", "close to", "far from"
    ],
    "quantity": [
        "single", "multiple", "pair", "few", "several", "many", "one", "two",
        "three", "some", "all", "both"
    ]
}

# Flatten all attributes
ALL_ATTRIBUTES = []
for category, attrs in ATTRIBUTES.items():
    ALL_ATTRIBUTES.extend(attrs)

# Action verbs (for parsing, not extraction)
ACTION_VERBS = [
    "find", "locate", "show", "get", "bring", "fetch", "grab", "pick up",
    "look for", "search for", "identify", "point to", "detect", "see"
]

# Model configuration
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 64
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10
WARMUP_STEPS = 500

# Label schema (BIO tagging)
LABELS = ["O", "B-OBJ", "I-OBJ", "B-ATTR", "I-ATTR"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

# Paths
DATA_DIR = "data"
MODEL_DIR = "models"
OUTPUT_DIR = "output"
