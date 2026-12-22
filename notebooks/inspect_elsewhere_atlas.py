from datasets import load_dataset

# Load Dataset C
dataset = load_dataset(
    "aayush-decoder/elsewhere-atlas"
)

print("\n========== DATASET C ==========")

print(dataset)

# Inspect every split
for split_name in dataset:

    data = dataset[split_name]

    print("\nSplit:", split_name)

    print("Number of examples:", len(data))

    print("\nColumn names:")
    print(data.column_names)

    print("\nFeatures:")
    print(data.features)

    print("\nFirst example:")

    print(data[0])