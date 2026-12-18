import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M"
)

# Load pretrained model
model = AutoModel.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M"
)

# Input sentence
text = "The capital of India is New Delhi."

# Tokenization
inputs = tokenizer(text, return_tensors="pt")

print("Token IDs:")
print(inputs["input_ids"])

# Get embedding layer
embedding_layer = model.get_input_embeddings()

# Convert token IDs into embeddings
embeddings = embedding_layer(inputs["input_ids"])

print("\nEmbedding Shape:")
print(embeddings.shape)

print("\nFirst Token Embedding:")
print(embeddings[0][0])

print("\nEmbedding Dimension:")
print(embeddings.shape[-1])