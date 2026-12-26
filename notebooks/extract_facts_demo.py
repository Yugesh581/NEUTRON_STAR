from datasets import load_dataset

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

target = "Ghatforte Scanner"

print("========== FACT EXTRACTION DEMO ==========")

for example in data:

    text = example["text"]

    if target.lower() in text.lower():

        print("\nRecord ID:", example["id"])
        print("Original text:", text)

        # Display the record as a potential fact source
        print("Potential fact source:", target)

        print("-" * 80)