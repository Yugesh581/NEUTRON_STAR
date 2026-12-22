from datasets import load_dataset

dataset = load_dataset("ServiceNow/repliqa")

data = dataset["repliqa_0"]

answerable = 0
unanswerable = 0

for example in data:

    answer = example["answer"].strip()

    if answer.upper() == "UNANSWERABLE":
        unanswerable += 1
    else:
        answerable += 1

print("Total examples:", len(data))

print("Answerable:", answerable)

print("Unanswerable:", unanswerable)

print(
    "Answerable percentage:",
    round(answerable / len(data) * 100, 2)
)

print(
    "Unanswerable percentage:",
    round(unanswerable / len(data) * 100, 2)
)


# Display one example of each type

for example in data:

    if example["answer"].strip().upper() == "UNANSWERABLE":

        print("\n========== UNANSWERABLE EXAMPLE ==========")

        print("Context:", example["document_extracted"][:500])

        print("Question:", example["question"])

        print("Answer:", example["answer"])

        break