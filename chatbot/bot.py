import json
import random

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load intents
with open("intents.json") as f:
    data = json.load(f)

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

patterns = []
tags = []

# Extract all patterns
for intent in data["intents"]:

    for pattern in intent["patterns"]:

        patterns.append(pattern.lower())
        tags.append(intent["tag"])

# Create embeddings for all patterns
pattern_embeddings = model.encode(patterns)

def get_response(user_input):

    # Embed user input
    user_embedding = model.encode([user_input.lower()])

    # Compare similarities
    similarities = cosine_similarity(
        user_embedding,
        pattern_embeddings
    )

    # Best match index
    best_match = similarities.argmax()

    # Confidence score
    confidence = similarities[0][best_match]

    # Get matched tag
    matched_tag = tags[best_match]

    # Threshold
    if confidence < 0.35:
        return {
            "response": "I don't understand",
            "confidence": float(confidence)
        }

    # Find intent response
    for intent in data["intents"]:

        if intent["tag"] == matched_tag:

            response = random.choice(intent["responses"])

            return {
                "intent": matched_tag,
                "response": response,
                "confidence": float(confidence)
            }

    return {
        "response": "I don't understand"
    }