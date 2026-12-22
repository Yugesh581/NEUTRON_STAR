from datasets import load_dataset

# 1. Load dataset
dataset = load_dataset("ServiceNow/repliqa")

data = dataset["repliqa_0"]

print("Original dataset size:", len(data))


# 2. Create formatting function
def format_example(example):

    question = example["question"]
    answer = example["answer"]

    text = (
        f"Question: {question}\n"
        f"Answer: {answer}"
    )

    return {
        "text": text
    }


# 3. Apply formatting
processed_data = data.map(format_example)


# 4. Keep only required column
processed_data = processed_data.remove_columns(
    [
        column
        for column in processed_data.column_names
        if column != "text"
    ]
)


# 5. Display results
print("\nProcessed dataset:")
print(processed_data)

print("\nFirst processed example:")
print(processed_data[0]["text"])


# 6. Save dataset
processed_data.save_to_disk(
    "data/processed/repliqa_formatted"
)

print("\nDataset saved successfully!")