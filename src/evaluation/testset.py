from __future__ import annotations

from typing import Any

import pandas as pd

from core.utils import first_sentence, write_json


def build_test_set(df: pd.DataFrame, output_path) -> list[dict[str, Any]]:
    """Tao bo evaluation set tu cleaned dataframe.

    Pseudo-code:
    1. Kiem tra so luong document toi thieu.
    2. Chon mot so paper dai dien.
    3. Tao nhieu loai cau hoi:
       - summary
       - authors
       - date
       - categories
    4. Moi row can co:
       - id
       - question_type
       - question
       - ground_truth
       - ground_truth_doc_ids
    5. Ghi file JSON vao output_path.
    """
    if df.empty:
        raise ValueError("Cannot build a test set from an empty cleaned dataframe.")

    selected = df.head(min(4, len(df))).reset_index(drop=True)
    samples: list[dict[str, Any]] = []
    question_types = [
        ("summary", "What is the main summary of '{title}'?", lambda row: first_sentence(str(row["summary"]))),
        ("authors", "Who authored '{title}'?", lambda row: str(row["authors_joined"])),
        ("date", "When was '{title}' published?", lambda row: str(row["published"])),
        ("categories", "What categories are listed for '{title}'?", lambda row: str(row["categories_joined"])),
    ]

    counter = 1
    for _, row in selected.iterrows():
        for question_type, template, answer_builder in question_types:
            title = str(row["title"])
            samples.append(
                {
                    "id": f"q{counter:03d}",
                    "question_type": question_type,
                    "question": template.format(title=title),
                    "ground_truth": answer_builder(row),
                    "ground_truth_doc_ids": [str(row["paper_id"])],
                }
            )
            counter += 1

    write_json(output_path, samples)
    return samples
