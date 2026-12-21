from datasets import load_dataset

dataset_name = "ServiceNow/repliqa"

dataset = load_dataset(dataset_name)

print("\nDATASET INFORMATION")
print(dataset)

for split in dataset:

    print("\nSPLIT:", split)

    data = dataset[split]

    print("Number of examples:", len(data))

    print("Columns:", data.column_names)

    print("\nFirst example:")
    print(data[0])