from datasets import load_dataset

# Dataset name
dataset_name = "jwkirchenbauer/fictionalqa"

# Download and load dataset
dataset = load_dataset(dataset_name)

# Display dataset information
print("\nDATASET INFORMATION")
print(dataset)

# Display available splits
print("\nAVAILABLE SPLITS")

for split in dataset:
    print(split)

# Select the first available split
split_name = list(dataset.keys())[0]

data = dataset[split_name]

# Display number of examples
print("\nNUMBER OF EXAMPLES")
print(len(data))

# Display column names
print("\nCOLUMN NAMES")
print(data.column_names)

# Display first example
print("\nFIRST EXAMPLE")
print(data[0])