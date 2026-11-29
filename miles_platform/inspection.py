"""Bounded, workspace-owned previews for the training console."""

import json
from collections import Counter
from pathlib import Path

from fastapi import HTTPException


def dataset_detail(store, dataset_id):
    row = store.one("SELECT * FROM datasets WHERE id=?", (dataset_id,))
    if not row:
        raise HTTPException(404, "Dataset not found")
    result = {key: value for key, value in row.items() if key != "path"}
    result["splits"] = {}
    for split in ("train", "eval"):
        rows = [json.loads(line) for line in (Path(row["path"]) / f"{split}.jsonl").read_text().splitlines()]
        labels = Counter(item["label"] for item in rows)
        result["splits"][split] = {
            "rows": len(rows),
            "unique_labels": len(labels),
            "label_counts": labels.most_common(32),
            "preview": rows[:20],
        }
    return result


def evaluation_detail(store, evaluation_id):
    row = store.one("SELECT * FROM evaluations WHERE id=?", (evaluation_id,))
    if not row:
        raise HTTPException(404, "Evaluation not found")
    row["results"] = json.loads(row["results"])
    return row
