from datasets import load_dataset

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

target = "Bayan Fair"

print(f"========== RECORDS CONTAINING {target} ==========")

count = 0

for example in data:
    text = example["text"]

    if target.lower() in text.lower():
        print("\nID:", example["id"])
        print("Text:", text)
        print("-" * 80)

        count += 1

        if count == 15:
            break

print("\nDisplayed records:", count)