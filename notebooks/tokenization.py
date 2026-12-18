from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M"
)

# Input sentence
text = "The capital of India is New Delhi."

# Convert text into tokens
tokens = tokenizer.tokenize(text)

print("Original Text:")
print(text)

print("\nTokens:")
print(tokens)

# Convert tokens into numerical IDs
token_ids = tokenizer.encode(text)

print("\nToken IDs:")
print(token_ids)

# Convert IDs back into text
decoded_text = tokenizer.decode(token_ids)

print("\nDecoded Text:")
print(decoded_text)



sentences = [
    "I love Artificial Intelligence.",
    "Machine Learning is interesting.",
    "Unbelievable things happen.",
    "I am learning NLP."
]

for sentence in sentences:

    tokens = tokenizer.tokenize(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Number of tokens:", len(tokens))