from datasets import load_dataset

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

targets = [
    "Octávio Pires",
    "Caleb Vashisht",
    "Yaroslava Ponomarev",
    "Arjun Kadam"
]

for target in targets:

    print("\n" + "=" * 80)
    print("SEARCHING FOR:", target)
    print("=" * 80)

    count = 0

    for example in data:

        if target.lower() in example["text"].lower():

            print("\nID:", example["id"])
            print("Text:", example["text"])

            count += 1

            if count == 10:
                break

    print("\nRecords displayed:", count)