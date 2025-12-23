# import json
# import random

# # Some attributes and objects
# colors = ["red", "blue", "green", "yellow", "white", "black", "pink", "orange"]
# shapes = ["round", "square", "cylindrical", "triangular"]
# sizes = ["small", "large", "tall", "short", "tiny", "huge"]
# materials = ["plastic", "metal", "wooden", "glass"]

# objects = ["bottle", "chair", "table", "box", "bag", "ball", "cup", "phone", "laptop", "book"]

# patterns = [
#     "find me the {attr} {obj}",
#     "show me the {attr} {obj}",
#     "locate the {attr} {obj}",
#     "where is the {attr} {obj}",
#     "point me to the {attr} {obj}",
#     "lead me to the {attr} {obj}",
#     "can you find the {attr} {obj}",
#     "search for the {attr} {obj}",
#     "look for the {attr} {obj}",
#     "bring me the {attr} {obj}",
# ]

# examples = []

# def annotate(text, attr, obj):
#     attr_start = text.lower().find(attr)
#     attr_end = attr_start + len(attr)
#     obj_start = text.lower().find(obj, attr_end)
#     obj_end = obj_start + len(obj)
#     return {
#         "text": text,
#         "entities": [
#             [attr_start, attr_end, "ATTRIBUTE"],
#             [obj_start, obj_end, "OBJECT"]
#         ]
#     }

# # Generate around 200 examples
# for _ in range(200):
#     attr_type = random.choice([colors, shapes, sizes, materials])
#     attr = random.choice(attr_type)
#     obj = random.choice(objects)
#     pattern = random.choice(patterns)
#     sentence = pattern.format(attr=attr, obj=obj)
#     examples.append(annotate(sentence, attr, obj))

# # Save JSONL
# output_path = r"E:\FYP\object_attribute_ner.jsonl"
# with open(output_path, "w", encoding="utf-8") as f:
#     for ex in examples:
#         json.dump(ex, f)
#         f.write("\n")

# print(f"✅ Dataset saved to {output_path} with {len(examples)} examples.")

with open(r"E:\FYP\object_attribute_ner.jsonl", "r", encoding="utf-8") as f:
    for i in range(5):
        print(f.readline().strip())
