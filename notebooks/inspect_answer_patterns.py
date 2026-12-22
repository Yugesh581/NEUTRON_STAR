from datasets import load_dataset
from collections import Counter

dataset = load_dataset("ServiceNow/repliqa")

data = dataset["repliqa_0"]

answers = data["answer"]

# Count most common answers
answer_counts = Counter(answers)

print("========== MOST COMMON ANSWERS ==========")

for answer, count in answer_counts.most_common(20):

    print("\nCount:", count)
    print("Answer:", answer)


# Search for potentially unanswerable responses
keywords = [
    "not found",
    "not mentioned",
    "cannot be determined",
    "insufficient information",
    "not available",
    "no information"
]

print("\n========== POTENTIALLY UNANSWERABLE ANSWERS ==========")

for keyword in keywords:

    count = sum(
        keyword.lower() in answer.lower()
        for answer in answers
    )

    print(keyword, ":", count)