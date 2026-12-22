from datasets import load_dataset

# Load FictionalQA
fictionalqa = load_dataset("jwkirchenbauer/fictionalqa")

print("\n========== FICTIONALQA ==========")

data = fictionalqa["train"]

print("Total examples:", len(data))

print("\nWriting styles:")
print(data.unique("style"))

print("\nFirst 5 styles:")
for i in range(min(5, len(data))):
    print(data[i]["style"])

print("\nAverage fiction length:")

lengths = [len(row["fiction"]) for row in data]

average_length = sum(lengths) / len(lengths)

print(average_length)


# Load RepLiQA
repliqa = load_dataset("ServiceNow/repliqa")

print("\n========== REPLiQA ==========")

total_examples = 0

for split_name in repliqa:

    split_data = repliqa[split_name]

    print("\nSplit:", split_name)
    print("Examples:", len(split_data))

    total_examples += len(split_data)

print("\nTotal RepLiQA examples:", total_examples)

print("\nAvailable topics:")

topics = repliqa["repliqa_0"].unique("document_topic")

print(topics)