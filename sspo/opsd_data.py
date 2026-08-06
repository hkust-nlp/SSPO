#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}: {exc}") from exc
            data.append(item)
    return data


def convert_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for i, item in enumerate(raw_records):
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()

        if not question:
            raise ValueError(f"Empty question at index {i}")
        if not answer:
            raise ValueError(f"Empty answer at index {i}")

        extra_info: dict[str, Any] = {
            "id": str(item.get("idx", f"sample_{i}")),
            "question": question,
            "answer": answer,
            "ground_truth": answer,
            "evidence_list": item.get("evidence_list") or [],
            "browse_cnt": int(item.get("browse_cnt", 0) or 0),
            "search_cnt": int(item.get("search_cnt", 0) or 0),
            "data_source": str(item.get("data_source", "deepforge")),
        }

        converted.append(
            {
                "prompt": [{"role": "user", "content": "placeholder"}],
                "reward_model": {
                    "style": "rule",
                    "ground_truth": None,
                },
                "extra_info": extra_info,
            }
        )
    return converted


def dump_parquet(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert evidence_anchors.jsonl to verl-format parquet for OPSD training.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evidence_anchors.jsonl"),
        help="Path to source JSONL file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("search-opsd-data.parquet"),
        help="Path to output parquet file",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    raw_records = load_jsonl(args.input)
    converted = convert_records(raw_records)
    dump_parquet(args.output, converted)

    print(f"Loaded raw records: {len(raw_records)}")
    print(f"Converted records: {len(converted)}")
    print(f"Output verl parquet: {args.output}")


if __name__ == "__main__":
    main()
