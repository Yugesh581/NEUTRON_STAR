from datasets import load_dataset

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

targets = [
    "Octávio Pires",
    "Ghatforte Scanner",
    "Higashinizh Science Council",
    "Starmegh"
]

print("========== ENTITY FREQUENCY REPORT ==========")

for target in targets:

    matching_records = []

    for example in data:
        if target.lower() in example["text"].lower():
            matching_records.append(example)

    print("\nEntity:", target)
    print("Total occurrences:", len(matching_records))

    print("Record IDs:")

    for example in matching_records:
        print(example["id"])