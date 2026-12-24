from datasets import load_dataset
from collections import defaultdict
import re

# Load dataset
print("Loading Elsewhere Atlas...")
dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

print("Total records:", len(data))

# Pattern to identify consecutive capitalized words
pattern = re.compile(
    r"\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+"
    r"(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)*"
)

# Store the record IDs in which each candidate appears
entity_records = defaultdict(set)

print("\nExtracting candidate entities...")

for example in data:
    text = example["text"]
    record_id = example["id"]

    candidates = pattern.findall(text)

    # Avoid counting the same candidate twice in one record
    for candidate in set(candidates):
        # Keep only phrases containing at least two words
        if len(candidate.split()) >= 2:
            entity_records[candidate].add(record_id)

# Find candidates appearing in multiple records
repeated_entities = {
    name: record_ids
    for name, record_ids in entity_records.items()
    if len(record_ids) > 1
}

# Sort by number of records
sorted_entities = sorted(
    repeated_entities.items(),
    key=lambda item: len(item[1]),
    reverse=True
)

print("\n========== ENTITY OVERLAP RESULTS ==========")

print("Unique candidate phrases:", len(entity_records))
print("Repeated candidate phrases:", len(repeated_entities))

print("\nTop 50 repeated candidates:\n")

for name, record_ids in sorted_entities[:50]:
    print(f"{name}: appears in {len(record_ids)} records")

print("\n========== SAMPLE RECORD IDS ==========")

for name, record_ids in sorted_entities[:10]:
    print(f"\n{name}")
    print("Record IDs:", list(record_ids)[:10])