import json
import os
import random
import re
import time
from typing import List

import requests
from openai import OpenAI
from rllm.rewards.reward_types import RewardConfig, RewardOutput
from rllm.tools.tool_base import Tool, ToolOutput


class SearchTool(Tool):
    NAME = "search"
    DESCRIPTION = "Web search."

    def __init__(self, name: str = NAME, description: str = DESCRIPTION, timeout: float = 30.0):
        self.timeout = timeout
        super().__init__(name=name, description=description)

    @property
    def json(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "description": "Queries sent to the configured web-search backend.",
                            "items": {"type": "string"},
                        }
                    },
                    "required": ["queries"],
                },
            },
        }

    def forward(self, queries: List[str], max_results_per_query: int = 10, max_retries: int = 3) -> ToolOutput:
        url = os.environ.get("SEARCH_URL", "https://google.serper.dev/search")
        api_key = os.environ["SERPER_API_KEY"]
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
        all_results = []
        for query in queries:
            if not query or not isinstance(query, str):
                continue
            error = None
            for attempt in range(max_retries + 1):
                if attempt:
                    time.sleep(random.uniform(1, 5))
                try:
                    response = requests.post(
                        url,
                        json={"q": query, "num": max_results_per_query},
                        headers=headers,
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    for result in response.json().get("organic", []):
                        all_results.append(
                            {
                                "title": result.get("title", ""),
                                "url": result.get("link", ""),
                                "snippet": result.get("snippet", ""),
                                "error": False,
                            }
                        )
                    break
                except requests.RequestException as exc:
                    error = str(exc)
            else:
                all_results.append({"error": True, "message": error or "Search failed"})
        return ToolOutput(name=self.name, output=json.dumps(all_results, ensure_ascii=False))


def _jina_read(url: str, max_retries: int = 3) -> str:
    headers = {"Authorization": f"Bearer {os.environ.get('JINA_API_KEY', '')}"}
    last_error = None
    for attempt in range(max_retries + 1):
        if attempt:
            time.sleep(random.uniform(1, 5))
        try:
            response = requests.get(f"https://r.jina.ai/{url}", headers=headers, timeout=300)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_error = str(exc)
    return f"[Jina read error] {last_error}"


class BrowseTool(Tool):
    NAME = "browse"
    DESCRIPTION = "Explore specific information in a URL."

    def __init__(self, name: str = NAME, description: str = DESCRIPTION, timeout: float = 300.0):
        self.timeout = timeout
        super().__init__(name=name, description=description)

    @property
    def json(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "query": {"type": "string"},
                    },
                    "required": ["url", "query"],
                },
            },
        }

    def forward(self, url: str, query: str, max_tokens_per_url: int = 200000, max_retries: int = 3) -> ToolOutput:
        text = _jina_read(url)
        if len(text) > max_tokens_per_url:
            half = max_tokens_per_url // 2
            text = text[:half] + "... [TOO LONG, MIDDLE OMITTED] ..." + text[-half:]
        client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ["OPENAI_BASE_URL"],
            timeout=self.timeout,
            max_retries=max_retries,
        )
        response = client.chat.completions.create(
            model=os.environ["BROWSE_MODEL"],
            messages=[
                {"role": "system", "content": "Answer concisely using only the provided webpage."},
                {"role": "user", "content": f"URL: {url}\nQuery: {query}\n\n{text}"},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        return ToolOutput(name=self.name, output=response.choices[0].message.content or "")


def _judge(question: str, answer: str, truth: str) -> float:
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        timeout=300.0,
    )
    prompt = f"""Judge whether the response to the question matches the correct answer.

[question]: {question}
[response]: {answer}
[correct_answer]: {truth}

Output a short explanation followed by exactly `correct: yes` or `correct: no`."""
    for attempt in range(10):
        try:
            response = client.chat.completions.create(
                model=os.environ["JUDGE_MODEL"],
                messages=[{"role": "user", "content": prompt}],
                temperature=0.6,
                top_p=0.95,
                max_tokens=8192,
            )
            match = re.search(r"correct:\s*(yes|no)", response.choices[0].message.content or "", re.I)
            return 1.0 if match and match.group(1).lower() == "yes" else 0.0
        except Exception:
            if attempt == 9:
                return 0.0
            time.sleep(0.5 * (2**attempt))
    return 0.0


class RewardLLMJudgerFn:
    def __init__(self, config: RewardConfig):
        self.config = config

    def __call__(self, task_info: dict, action: str) -> RewardOutput:
        clean_action = action.strip()
        reward = 0.0
        if "<tool_call>" in clean_action or "</tool_call>" in clean_action:
            return RewardOutput(reward=reward, is_correct=False)
        if re.match(r"^<think>.*?</think>.*$", clean_action, re.DOTALL):
            reward += 0.2
            clean_action = clean_action.split("</think>")[-1].strip()
        if clean_action:
            reward += _judge(task_info["question"], clean_action, task_info["ground_truth"])
        return RewardOutput(reward=reward, is_correct=True)

