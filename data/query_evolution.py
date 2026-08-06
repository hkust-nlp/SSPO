import re
import os
import sys
sys.path = ["./"] + sys.path
from openai import OpenAI
import json
from argparse import ArgumentParser
import time
from tqdm import tqdm
from multiprocessing import Pool, Manager

from tools import TOOL_SCHEMA, TOOL_MAPPING
from config import GLOBAL_CONFIG
from utils import messages_to_dict



def query_evolution(orig_question, truth, seed, idx, output_path):
    client = OpenAI(
        base_url=GLOBAL_CONFIG["DEEPSEEK_BASE_URL"],
        api_key=GLOBAL_CONFIG["DEEPSEEK_API_KEY"],
        timeout=60.0,
        max_retries=3,
    )
    
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""You must **significantly increase** the difficulty of the following question while ensuring the correct answer remains **uniquely identifiable**.

    Original question: {orig_question}
    Original truth: {truth}\n\n"""
                },
                {
                    "type": "text",
                    "cache_control": {"type": "ephemeral"},
                    "text": """You **must aggressively** apply ALL of the following strategies to make the question harder:
    1. **Remove highly specific clues**: delete dates, numbers, full names, institutions, awards, locations, publication names, etc.; keep only the minimal signals needed for unique identification
    2. **Blur and generalize**: replace concrete information with uncertain or approximate descriptions, while keeping the truth uniquely resolvable
    3. **Add distractor-like similar entities**: introduce misleading cues so shallow reasoning fails and deeper inference is required
    4. **Refer indirectly to the entity**: use less-common identifiers—predecessor/successor relationships, indirect influence, obscure nicknames, abstract impact, associated figures, etc.
    5. **Iterative escalation**: perform **5 evolution steps**; each step must remove or obscure at least one previously clear attribute, and be **strictly harder** than the previous version
    6. Ensure **uniqueness of the final truth**: despite the ambiguity, the question must still map to the exact same truth

    You may use search and browsing tools to verify uniqueness during rewriting.

    ---

    Output format:

    For each iteration:
    <question>
    {more difficult question version}
    </question>

    After the 5th iteration, output the final result:
    <answer>
    <question>{the most difficult version}</question>
    <truth>{the exact same truth}</truth>
    </answer>

    Do NOT include any other explanations, comments, or formats.
    If any iteration fails to increase difficulty, the task is considered failed."""
                }
            ]
        }
    ]


    extra_body = {"reasoning": {"enabled": True}}

    if "provider_only" in GLOBAL_CONFIG and GLOBAL_CONFIG["provider_only"]:
        provider_list = GLOBAL_CONFIG["provider_only"]
        if len(provider_list) > 0:
            extra_body["provider"] = {
                "only": provider_list
            }

    request = {
        "model": GLOBAL_CONFIG["model_explore_model"],
        "tools": TOOL_SCHEMA,
        "messages": messages,
        "extra_body": extra_body,
    }

    browse_cnt = search_cnt = 0
    question = truth = None
    finish_reason = "continue"

    # print(idx)

    while finish_reason != "stop":
        # print("--------------------------------")
        model_return = client.chat.completions.create(**request).choices[0]
        response = model_return.message
        finish_reason = model_return.finish_reason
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
                    tool_response = {
                        "error": True,
                        "message": str(e),
                    }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_response, ensure_ascii=False),
                    }
                )
                request["messages"] = messages

    final_answer = messages[-1].content
    question_matches = list(re.finditer(r"<question>(.*?)</question>", final_answer, re.DOTALL))
    if question_matches:
        question = question_matches[-1].group(1).strip()
    truth_matches = list(re.finditer(r"<truth>(.*?)</truth>", final_answer, re.DOTALL))
    if truth_matches:
        truth = truth_matches[-1].group(1).strip()

    qa_res = None
    if question is not None and truth is not None:
        qa_res = {
            "seed": seed,
            "idx": idx,
            "question": question,
            "truth": truth,
            "browse_cnt": browse_cnt,
            "search_cnt": search_cnt,
        }

    messages_dict = messages_to_dict(messages)
    os.makedirs("dumps", exist_ok=True)
    with open(f"{output_path}/evolution_messages_{idx}.jsonl", "w", encoding="utf-8") as f:
        for message in messages_dict:
            f.write(json.dumps(message, ensure_ascii=False) + "\n")

    return qa_res


def worker(args):
    orig_question, truth, seed, idx, output_path = args
    try:
        return query_evolution(orig_question, truth, seed, idx, output_path)
    except Exception as e:
        print(f"Error in worker for idx {idx}: {e}")
        return None


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--qa_file", type=str, default="data/qa_results.jsonl")
    parser.add_argument("--output_file", type=str, default="data/query_evolution_results.jsonl")
    parser.add_argument("--num_procs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()


    output_path = f"dumps/{args.output_file.split('/')[-1].split('.')[0]}"
    os.makedirs(output_path, exist_ok=True)

    processed_indices = set()
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as f:
            for line in f:
                qa = json.loads(line.strip())
                processed_indices.add(qa["idx"])

    qa_list = []
    with open(args.qa_file, "r", encoding="utf-8") as f:
        for line in f:
            qa = json.loads(line.strip())
            if qa["idx"] in processed_indices:
                continue
            qa_list.append(qa)

    os.makedirs("data", exist_ok=True)

    total_needed = len(qa_list)
    
    # Use Manager for shared state across processes
    manager = Manager()
    current_index = manager.Value('i', 0)
    index_lock = manager.Lock()
    collected_count = manager.Value('i', 0)
    collected_lock = manager.Lock()
    failed_indices = manager.list()  # 存储失败的索引，等待重试
    failed_lock = manager.Lock()

    def get_next_index():
        """Thread-safe function to get next available index, 优先从失败队列中获取"""
        with failed_lock:
            if len(failed_indices) > 0:
                # 优先处理失败的任务
                return failed_indices.pop(0)
        
        with index_lock:
            if current_index.value < total_needed:
                idx = current_index.value
                current_index.value += 1
                return idx
            return None

    with open(args.output_file, "a", encoding="utf-8") as out_f:
        with Pool(processes=args.num_procs) as pool:
            bar = tqdm(total=total_needed, desc="Evolving Queries")
            pending = set()

            def schedule_task():
                idx = get_next_index()
                if idx is None:
                    return None
                qa = qa_list[idx]
                orig_question = qa["question"]
                orig_truth = qa["truth"]
                seed = qa["seed"]
                qa_idx = qa["idx"]
                # 将索引和AsyncResult一起返回，以便失败时能够重新调度
                async_result = pool.apply_async(worker, args=((orig_question, orig_truth, seed, qa_idx, output_path),))
                return (idx, async_result)

            # Fill initial task slots
            for _ in range(min(args.num_procs, total_needed)):
                task = schedule_task()
                if task is not None:
                    pending.add(task)

            while True:
                finished = [(idx, r) for idx, r in pending if r.ready()]
                if not finished:
                    # Check if all tasks are scheduled and completed
                    with index_lock, failed_lock:
                        all_scheduled = current_index.value >= total_needed
                        no_failed_tasks = len(failed_indices) == 0
                    if all_scheduled and no_failed_tasks and len(pending) == 0:
                        break
                    time.sleep(0.1)
                    continue

                for idx, r in finished:
                    pending.remove((idx, r))
                    success = False
                    try:
                        qa = r.get()
                        if qa is not None:
                            with collected_lock:
                                out_f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                                out_f.flush()
                                collected_count.value += 1
                                bar.update(1)
                            success = True
                    except Exception as e:
                        print(f"Error getting result from worker for idx {idx}: {e}")
                    
                    # 如果任务失败，将索引重新添加到失败队列等待重试
                    if not success:
                        with failed_lock:
                            failed_indices.append(idx)
                        print(f"Task for idx {idx} failed, will retry later")
                    
                    # Schedule next task if available
                    task = schedule_task()
                    if task is not None:
                        pending.add(task)
                
                # 检查是否所有任务都已成功完成
                with index_lock, failed_lock, collected_lock:
                    all_scheduled = current_index.value >= total_needed
                    no_failed_tasks = len(failed_indices) == 0
                    all_collected = collected_count.value >= total_needed
                if all_scheduled and no_failed_tasks and all_collected and len(pending) == 0:
                    break

            bar.close()
            pool.terminate()
            pool.join()