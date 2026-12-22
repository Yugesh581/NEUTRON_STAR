from datasets import load_dataset

# Load RepLiQA
dataset = load_dataset("ServiceNow/repliqa")

print("========== REPLiQA DATA QUALITY ==========")

for split_name in dataset:

    data = dataset[split_name]

    print("\nSplit:", split_name)

    print("Total rows:", len(data))

    # Missing values
    print("\nMissing values:")

    columns = [
        "document_id",
        "question",
        "answer",
        "long_answer",
        "document_extracted"
    ]

    for column in columns:

        missing = sum(
            1 for value in data[column]
            if value is None or str(value).strip() == ""
        )

        print(column, ":", missing)

    # Duplicate questions
    questions = data["question"]

    print(
        "\nUnique questions:",
        len(set(questions))
    )

    print(
        "Duplicate questions:",
        len(questions) - len(set(questions))
    )

    # Average question length
    avg_question_length = sum(
        len(q) for q in questions if q
    ) / len(questions)

    print(
        "Average question length:",
        round(avg_question_length, 2)
    )

    # Average answer length
    answers = data["answer"]

    avg_answer_length = sum(
        len(a) for a in answers if a
    ) / len(answers)

    print(
        "Average answer length:",
        round(avg_answer_length, 2)
    )

    break