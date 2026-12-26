from datasets import load_dataset
from collections import Counter, defaultdict
from pathlib import Path
import json

print("Loading Elsewhere Atlas...")

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

entity_counts = Counter()
entity_records = defaultdict(list)

print("Extracting candidate subjects...")

for example in data:
    text = example["text"]
    record_id = example["id"]

    # Identify records using the em-dash format
    if " — " not in text:
        continue

    subject = text.split(" — ", 1)[0].strip()

    # Basic filtering
    if not subject or len(subject) > 100:
        continue

    entity_counts[subject] += 1
    entity_records[subject].append(record_id)

print("\n========== ENTITY INDEX ==========")

print("Unique candidate subjects:", len(entity_counts))

print("\n========== TOP 30 CANDIDATES ==========")

for entity, count in entity_counts.most_common(30):
    print(f"{entity}: {count} records")

# Save the complete index
results = []

for entity, count in entity_counts.most_common():
    results.append({
        "entity": entity,
        "record_count": count,
        "source_record_ids": entity_records[entity]
    })

output_path = Path("data/entity_index.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("\nSaved entity index to:", output_path)