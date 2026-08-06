import sys
sys.path.append(".")
import os
import re
from openai import OpenAI
import json
from argparse import ArgumentParser
import random
import time
from tqdm import tqdm
from multiprocessing import Pool
from dotenv import load_dotenv
load_dotenv()

from tools import TOOL_SCHEMA, TOOL_MAPPING
from utils import APICreditExhaustedError, is_deepseek_balance_exhausted_error

prompt = """CRITICAL ROLE: You are a strict Verification Engine. Your sole mission is to find evidence that the [Standard Answer] SPECIFICALLY satisfies each constraint of the [Question].

STRATEGIC SEARCH MANDATE:
1. DECOMPOSE: Break the [Question] into independent, verifiable conditions.
2. ANCHORING SEARCH: For each condition, your search query MUST include the [Standard Answer] or be related to the [Standard Answer].
   - BAD Search: "who is the COOP leader in Amarillo" (This is solving)
   - GOOD Search: "Angela Margrave National Weather Service Amarillo COOP leader" (This is verifying)
3. PROVE SATISFACTION: A condition is only 'Verified' if you find a source that explicitly links the [Standard Answer] to that specific requirement.

OUTPUT FORMAT (Strict XML):
<evidences>
  <evidence>
    <condition>The specific requirement/condition extracted from the [Question]</condition>
    <source_title>The title of the source web page or article</source_title>
    <source_url>The full URL of the supporting web page</source_url>
    <explanation>Briefly explain how this evidence explicitly proves that the [Standard Answer] satisfies this specific condition</explanation>
  </evidence>
</evidences>

---
[Example Start]
Question: A U.S. citizen science initiative relies on volunteers to collect daily meteorological data. The data gathered is vital for a federal agency operating within the same department as the body responsible for mapping the ocean floor. The forecast office for a region known for a major city with a famous public art installation of partially buried cars has a specific leader for this program. What is the name of this program leader?
Answer: Angela Margrave

Your Output:
<evidences>
  <evidence>
    <condition>The forecast office must be located in a region known for a major city with a famous public art installation of partially buried cars.</condition>
    <source_title>Cadillac Ranch - Wikipedia</source_title>
    <source_url>https://en.wikipedia.org/wiki/Cadillac_Ranch</source_url>
    <explanation>The evidence shows that Cadillac Ranch is a famous art installation of half-buried cars located in Amarillo, Texas. This proves the required forecast office region is Amarillo.</explanation>
  </evidence>
  <evidence>
    <condition>The specific leader for this meteorological program at the identified forecast office (Amarillo) must match the answer.</condition>
    <source_title>National Weather Service - COOP Recruitment Amarillo</source_title>
    <source_url>https://www.weather.gov/ama/COOP_Recruitment</source_url>
    <explanation>The official NWS page explicitly lists Angela Margrave as the COOP Program Leader at the Amarillo, TX forecast office, confirming the standard answer perfectly satisfies the final requirement.</explanation>
  </evidence>
</evidences>
[Example End]
---

[Question]: {question}
[Answer]: {answer}
"""

def generate(quesiton: str, answer: str, idx: str):
    client = OpenAI(
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        timeout=60.0,
        max_retries=3,
    )
    messages = [
        {
            "role": "user",
            "content": prompt.format(question=quesiton, answer=answer)
        }
    ]

    extra_body = {"reasoning": {"enabled": True}}

    request = {
        "model": os.environ["MODEL"],
        "tools": TOOL_SCHEMA,
        "messages": messages,
        "extra_body": extra_body,
    }

    browse_cnt = search_cnt = 0
    evidence_list = []
    finish_reason = "continue"

    while finish_reason != "stop":
        max_retries = 3
        retry_count = 0
        model_return = None

        while retry_count < max_retries:
            try:
                model_return = client.chat.completions.create(**request).choices[0]
                break
            except Exception as e:
                if is_deepseek_balance_exhausted_error(e):
                    raise APICreditExhaustedError("deepseek", str(e))
                retry_count += 1
                if retry_count >= max_retries:
                    raise e
                print(f"Retry {retry_count}/{max_retries} after error: {e}")
                time.sleep(1)  # 等待1秒后重试

        response = model_return.message
        # print(response)
        finish_reason = model_return.finish_reason
        # print(f"Finish reason: {finish_reason}")
        messages.append(response)

        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name
                if tool_name == "browse":
                    browse_cnt += 1
                elif tool_name == "search":
                    search_cnt += 1
                tool_args = json.loads(tool_call.function.arguments)
                try:
                    tool_response = TOOL_MAPPING[tool_name](**tool_args)
                except Exception as e:
                    if isinstance(e, APICreditExhaustedError):
                        raise
                    tool_response = {
                        "error": True,
                        "message": str(e),
                    }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_response, ensure_ascii=False)
                    }
                )
                request["messages"] = messages

    final_answer = messages[-1].content
    evidence_blocks = re.findall(r"<evidence>(.*?)</evidence>", final_answer, re.DOTALL)
    for block in evidence_blocks:
        source_title_match = re.search(r"<source_title>(.*?)</source_title>", block, re.DOTALL)
        source_url_match = re.search(r"<source_url>(.*?)</source_url>", block, re.DOTALL)
        condition_match = re.search(r"<condition>(.*?)</condition>", block, re.DOTALL)
        explanation_match = re.search(r"<explanation>(.*?)</explanation>", block, re.DOTALL)

        if source_title_match and source_url_match and condition_match and explanation_match:
            evidence_list.append(
                {
                    "source_title": source_title_match.group(1).strip(),
                    "source_url": source_url_match.group(1).strip(),
                    "condition": condition_match.group(1).strip(),
                    "explanation": explanation_match.group(1).strip(),
                }
            )
        else:
            print(f"Warning: Incomplete evidence block found in final answer for idx {idx}. Skipping this block.")
            evidence_list = []
            break

    qa_res = None
    if len(evidence_list) > 0:
        qa_res = {
            "idx": idx,
            "question": quesiton,
            "answer": answer,
            "evidence_list": evidence_list,
            "browse_cnt": browse_cnt,
            "search_cnt": search_cnt,
        }

    return qa_res


def worker(args):
    question, answer, idx = args
    try:
        return {
            "stop_all": False,
            "qa": generate(question, answer, idx),
            "reason": None,
        }
    except APICreditExhaustedError as e:
        reason = f"{e.api_name} quota exhausted"
        if e.detail:
            reason = f"{reason}: {e.detail}"
        print(f"[STOP] {reason}")
        return {
            "stop_all": True,
            "qa": None,
            "reason": reason,
        }
    except Exception as e:
        print(e)
        return {
            "stop_all": False,
            "qa": None,
            "reason": str(e),
        }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--qa_file", type=str, default="dumps/deepforge-depth1234-10k.jsonl")
    parser.add_argument("--num_qa", type=int, default=100)
    parser.add_argument("--num_procs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--output_file", type=str, default="dumps/evidence_anchors.jsonl")
    args = parser.parse_args()

    qa_generated = set()
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as f:
            for qa_line in f:
                qa = json.loads(qa_line.strip())
                qa_generated.add(qa["idx"])

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    qas = []
    with open(args.qa_file, "r", encoding="utf-8") as f:
        for qa_line in f:
            qa = json.loads(qa_line.strip())
            qa_id = qa.get("id", qa.get("idx"))
            if qa_id not in qa_generated:
                qas.append(qa)

    total_needed = min(args.num_qa, len(qas))
    collected = 0

    with open(args.output_file, "a", encoding="utf-8") as out_f:
        with Pool(processes=args.num_procs) as pool:
            bar = tqdm(total=total_needed, desc="Generating QA")
            pending = set()
            stop_reason = None

            def schedule_task():
                qa = random.choice(qas)
                question = qa["question"]
                answer = qa.get("answer", qa.get("truth"))
                unique_id = qa.get("id", qa.get("idx"))
                return pool.apply_async(worker, args=((question, answer, unique_id),))

            # Fill initial task slots
            for _ in range(args.num_procs):
                pending.add(schedule_task())

            while collected < total_needed:
                finished = [r for r in pending if r.ready()]
                if not finished:
                    time.sleep(0.1)
                    continue

                for r in finished:
                    pending.remove(r)
                    result = r.get()
                    if result and result.get("stop_all"):
                        stop_reason = result.get("reason") or "api quota exhausted"
                        break

                    qa = result.get("qa") if result else None
                    if qa is not None:
                        out_f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                        out_f.flush()
                        collected += 1
                        bar.update(1)
                        if collected >= total_needed:
                            break
                    if collected < total_needed:
                        pending.add(schedule_task())

                if stop_reason:
                    print(f"\n[STOP] Pause all generation because {stop_reason}")
                    break

            bar.close()
            pool.terminate()
            pool.join()
