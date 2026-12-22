from datasets import load_dataset
from transformers import AutoTokenizer

# 1. Load tokenizer
model_name = "HuggingFaceTB/SmolLM2-360M"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Tokenizer loaded successfully!")


# 2. Load RepLiQA
dataset = load_dataset("ServiceNow/repliqa")

data = dataset["repliqa_0"]

print("Original examples:", len(data))


# 3. Split into training and validation
splits = data.train_test_split(
    test_size=0.1,
    seed=42
)

train_data = splits["train"]
val_data = splits["test"]

print("Training examples:", len(train_data))
print("Validation examples:", len(val_data))


# 4. Tokenization function
def tokenize_example(example):

    prompt = (
        f"Question: {example['question']}\n"
        "Answer: "
    )

    full_text = prompt + example["answer"]

    if tokenizer.eos_token:
        full_text += tokenizer.eos_token

    # Tokenize complete question-answer text
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=512,
        add_special_tokens=False
    )

    # Find prompt length
    prompt_tokens = tokenizer(
        prompt,
        add_special_tokens=False
    )

    prompt_length = len(prompt_tokens["input_ids"])

    # Labels are used to calculate training loss
    labels = tokenized["input_ids"].copy()

    # Ignore question tokens during loss calculation
    labels[:min(prompt_length, len(labels))] = [
        -100
    ] * min(prompt_length, len(labels))

    tokenized["labels"] = labels

    return tokenized


# 5. Apply tokenization
tokenized_train = train_data.map(
    tokenize_example,
    remove_columns=train_data.column_names
)

tokenized_val = val_data.map(
    tokenize_example,
    remove_columns=val_data.column_names
)


# 6. Display results
print("\n========== TOKENIZATION RESULTS ==========")

print("Training examples:", len(tokenized_train))
print("Validation examples:", len(tokenized_val))

print("\nFirst tokenized example:")

print(tokenized_train[0])

print("\nDecoded example:")

print(
    tokenizer.decode(
        tokenized_train[0]["input_ids"]
    )
)


# 7. Save tokenized datasets
tokenized_train.save_to_disk(
    "data/processed/repliqa_tokenized_train"
)

tokenized_val.save_to_disk(
    "data/processed/repliqa_tokenized_val"
)

print("\nTokenized datasets saved successfully!")