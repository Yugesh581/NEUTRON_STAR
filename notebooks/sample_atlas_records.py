from datasets import load_dataset
import random

dataset = load_dataset(
    "aayush-decoder/elsewhere-atlas"
)

data = dataset["train"]

# Fixed seed for reproducibility
random.seed(42)

# Select 30 random records
indices = random.sample(
    range(len(data)),
    30
)

print("========== RANDOM DATASET RECORDS ==========")

for index in indices:

    example = data[index]

    print("\nID:", example["id"])

    print("Text:", example["text"])

    print("-" * 80)