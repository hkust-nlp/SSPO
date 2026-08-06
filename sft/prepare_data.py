#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Web search.",
            "parameters": {
                "type": "object",
                "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse",
            "description": "Explore specific information in a URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}, "query": {"type": "string"}},
                "required": ["url", "query"],
            },
        },
    },
]


def convert_trajectory(record: dict) -> list[dict] | None:
    run = record.get("gpt-oss-120b")
    if not isinstance(run, dict) or run.get("correct") is not True:
        return None
    trajectory = run.get("trajectory") or []
    messages = []
    for index, step in enumerate(trajectory):
        role = step.get("role")
        content = step.get("content")
        if index == 0:
            messages.append({"role": role, "content": content, "tool_calls": None})
        elif index == len(trajectory) - 1:
            reasoning = (step.get("reasoning_content") or "").strip()
            messages.append(
                {
                    "role": role,
                    "content": f"<think>\n{reasoning}\n</think>\n\n{content or ''}",
                    "tool_calls": None,
                }
            )
        elif role == "assistant":
            tool_calls = step.get("tool_calls") or []
            if len(tool_calls) != 1:
                return None
            try:
                arguments = json.loads(tool_calls[0]["function"]["arguments"])
            except (KeyError, TypeError, json.JSONDecodeError):
                return None
            normalized_calls = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {
                        "name": call.get("function", {}).get("name"),
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
                for call in tool_calls
            ]
            reasoning = (step.get("reasoning_content") or "").strip()
            messages.append(
                {
                    "role": role,
                    "content": f"<think>\n{reasoning}\n</think>",
                    "tool_calls": normalized_calls,
                }
            )
        else:
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            messages.append({"role": role, "content": content, "tool_calls": None})
    return messages or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert accepted GPT-OSS trajectories to rLLM SFT parquet.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with args.input.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            messages = convert_trajectory(json.loads(line))
            if messages is not None:
                rows.append(
                    {
                        "id": f"traj_{len(rows)}",
                        "messages": messages,
                        "tools": TOOL_SCHEMA,
                        "enable_thinking": True,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.output, index=False)
    print(f"Converted {len(rows)} accepted trajectories to {args.output}")


if __name__ == "__main__":
    main()
