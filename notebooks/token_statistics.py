from datasets import load_dataset
from transformers import AutoTokenizer
import statistics

# 1. Load dataset
dataset = load_dataset(
    "aayush-decoder/elsewhere-atlas"
)

data = dataset["train"]

# 2. Load tokenizer
model_name = "HuggingFaceTB/SmolLM2-360M"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Tokenizer loaded:", model_name)

print("Total records:", len(data))


# 3. Calculate token lengths
token_lengths = []

for example in data:

    text = example["text"]

    tokens = tokenizer(
        text,
        add_special_tokens=True
    )

    token_lengths.append(
        len(tokens["input_ids"])
    )


# 4. Calculate statistics
print("\n========== TOKEN STATISTICS ==========")

print(
    "Total tokens:",
    sum(token_lengths)
)

print(
    "Average tokens:",
    round(statistics.mean(token_lengths), 2)
)

print(
    "Median tokens:",
    statistics.median(token_lengths)
)

print(
    "Minimum tokens:",
    min(token_lengths)
)

print(
    "Maximum tokens:",
    max(token_lengths)
)


# 5. Check sequence length distribution
print("\n========== SEQUENCE LENGTH ==========")

for limit in [64, 128, 256, 512, 1024]:

    count = sum(
        length > limit
        for length in token_lengths
    )

    print(
        f"Records exceeding {limit} tokens:",
        count
    )


# 6. Display examples
print("\n========== TOKENIZATION EXAMPLES ==========")

for i in range(3):

    text = data[i]["text"]

    encoded = tokenizer(
        text,
        add_special_tokens=True
    )

    print("\nID:", data[i]["id"])

    print("Text:", text)

    print("Token IDs:", encoded["input_ids"])

    print("Token count:", len(encoded["input_ids"]))

    print("Decoded:", tokenizer.decode(encoded["input_ids"]))