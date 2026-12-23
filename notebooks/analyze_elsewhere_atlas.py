from datasets import load_dataset
from collections import Counter
import statistics

# Load Dataset C
dataset = load_dataset("aayush-decoder/elsewhere-atlas")

data = dataset["train"]

print("========== BASIC INFORMATION ==========")

print("Total records:", len(data))

# 1. Display first 20 records
print("\n========== FIRST 20 RECORDS ==========")

for i in range(20):

    print("\nID:", data[i]["id"])
    print("Text:", data[i]["text"])


# 2. Calculate text lengths
lengths = [
    len(example["text"])
    for example in data
]

print("\n========== TEXT LENGTH STATISTICS ==========")

print("Average characters:", round(statistics.mean(lengths), 2))

print("Minimum characters:", min(lengths))

print("Maximum characters:", max(lengths))

print("Median characters:", statistics.median(lengths))


# 3. Check duplicate IDs
ids = data["id"]

print("\n========== ID CHECK ==========")

print("Unique IDs:", len(set(ids)))

print("Duplicate IDs:", len(ids) - len(set(ids)))


# 4. Check duplicate text
texts = data["text"]

print("\n========== TEXT DUPLICATE CHECK ==========")

print("Unique texts:", len(set(texts)))

print("Duplicate texts:", len(texts) - len(set(texts)))


# 5. Count records containing different relationship labels
relationships = Counter()

for text in texts:

    if " — " in text:

        attributes = text.split(" — ", 1)[1]

        for attribute in attributes.split(","):

            if ":" in attribute:

                relationship = attribute.split(":", 1)[0].strip()

                relationships[relationship] += 1


print("\n========== TOP 30 RELATIONSHIPS ==========")

for relationship, count in relationships.most_common(30):

    print(relationship, ":", count)