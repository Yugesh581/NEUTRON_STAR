from datasets import load_dataset
import json

dataset = load_dataset("aayush-decoder/elsewhere-atlas")
data = dataset["train"]

target = "Ghatforte Scanner"

facts = {}

for example in data:

    text = example["text"]

    if target.lower() not in text.lower():
        continue

    text_lower = text.lower()

    # Mass
    if "2184 grams" in text_lower:
        facts.setdefault(
            "mass",
            {"subject": target, "relation": "mass", "object": "2184 grams", "sources": []}
        )["sources"].append(example["id"])

    # Rated power
    if "59 watts" in text_lower:
        facts.setdefault(
            "rated_power",
            {"subject": target, "relation": "rated power", "object": "59 watts", "sources": []}
        )["sources"].append(example["id"])

    # Housing material
    if "carbon fibre" in text_lower:
        facts.setdefault(
            "housing_material",
            {"subject": target, "relation": "housing material", "object": "carbon fibre", "sources": []}
        )["sources"].append(example["id"])

    # Developer
    if "octávio pires" in text_lower:
        facts.setdefault(
            "developer",
            {"subject": target, "relation": "developer", "object": "Octávio Pires", "sources": []}
        )["sources"].append(example["id"])

    # Development year
    if "2017" in text_lower:
        facts.setdefault(
            "development_year",
            {"subject": target, "relation": "development year", "object": "2017", "sources": []}
        )["sources"].append(example["id"])

    # Prototype city
    if "purazim" in text_lower:
        facts.setdefault(
            "prototype_city",
            {"subject": target, "relation": "prototype city", "object": "Purazim", "sources": []}
        )["sources"].append(example["id"])

    # Sponsor
    if "higashinizh science council" in text_lower:
        facts.setdefault(
            "sponsor",
            {"subject": target, "relation": "sponsor", "object": "Higashinizh Science Council", "sources": []}
        )["sources"].append(example["id"])


print("========== EXTRACTED FACTS ==========")

for key, fact in facts.items():
    print("\n", fact)

print("\nTotal distinct relationships:", len(facts))

with open("data/ghatforte_facts.json", "w", encoding="utf-8") as file:
    json.dump(list(facts.values()), file, indent=4, ensure_ascii=False)

print("\nSaved to data/ghatforte_facts.json")