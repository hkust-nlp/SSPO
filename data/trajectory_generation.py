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

from tools import TEST_TOOL_SCHEMA, TOOL_MAPPING, judge, TOOL_SCHEMA
from config import GLOBAL_CONFIG
from utils import messages_to_dict



def test(question, truth, idx, output_path,):
    client = OpenAI(
        base_url=GLOBAL_CONFIG["traj_base_url"],
        api_key=GLOBAL_CONFIG["traj_api_key"],
        timeout=60.0,
        max_retries=3,
    )
    messages = [
#         {
#             "role": "user",
#             "content": f"""You need to answer the following question based on information from the internet: 
            
# {question} 

# You can use search and browse tools in this process. 
# Please provide the final answer in the <answer></answer> tag: 
# <answer> {{The answer to the question.}} </answer> 

# IMPORTANT: You must include the <answer> tag in your final response for the system to parse your answer correctly. Do not provide any other response format.
# """
#         },
        # {
        #     "role": "user",
        #     "content": f"""{question}"""
        # }
        {
            "role": "user",
            "content": f"""{question}
"""
        }
    ]

    extra_body = {"reasoning": {"enabled": True}}

    # if "test_provider_only" in GLOBAL_CONFIG and GLOBAL_CONFIG["test_provider_only"]:
    #     provider_list = GLOBAL_CONFIG["test_provider_only"]
    #     if len(provider_list) > 0:
    #         extra_body["provider"] = {
    #             "only": provider_list
    #         }

    request = {
        "model": GLOBAL_CONFIG["traj_model"],
        "tools": TOOL_SCHEMA,
        "messages": messages,
        "extra_body": extra_body,
        "tool_choice": "auto",
        "reasoning_effort": "high",
    }

    browse_cnt = search_cnt = turn_cnt =0
    answer = None
    finish_reason = "continue"

    # print(idx)

    while finish_reason != "stop":
        # print("--------------------------------")
        turn_cnt += 1
        
        max_retries = 3
        retry_count = 0
        model_return = None
        
        while retry_count < max_retries:
            try:
                model_return = client.chat.completions.create(**request).choices[0]
                break
            except Exception as e:
                retry_count += 1
                if retry_count >= max_retries:
                    raise e
                print(f"Retry {retry_count}/{max_retries} after error: {e}")
                time.sleep(1)  # 等待1秒后重试
        # model_return = client.chat.completions.create(**request).choices[0]
        response = model_return.message
        finish_reason = model_return.finish_reason

        # print("\n--------------------------------")
        # print("finish_reason: ", finish_reason)
        # print(response)
        # print("--------------------------------\n")

        # if response.tool_calls:
        #     response.content = None

        messages.append(response)
        # messages.append({
        #     "role": "assistant",
        #     "content": response.content,
        #     "tool_calls": response.tool_calls,
        #     "thinking": response.reasoning_content,
        #     "refusal": response.refusal,
        # })

        # print("\n--------------------------------")
        # print("finish_reason: ", finish_reason)
        # print(messages[-1])
        # print("\n--------------------------------")

        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name
                if tool_name == "browse":
                    browse_cnt += 1
                elif tool_name == "search":
                    search_cnt += 1
                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except Exception as e:
                    tool_response = {
                        "error": True,
                        "message": f"The tool-calling format is incorrect: {str(e)}",
                    }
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
    if final_answer is not None:
        # answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", final_answer, re.DOTALL))
        # if answer_matches:
        #     answer = answer_matches[-1].group(1).strip()
        answer = final_answer

    correct = False
    if answer is not None and judge(question, answer, truth):
        correct = True
        
    if answer is not None:
        qa_res = {
            "id": idx,
            "question": question,
            "truth": truth,
            "gpt-oss-120b": {
                "answer": answer,
                "trajectory": messages_to_dict(messages),
                "browse_cnt": browse_cnt,
                "search_cnt": search_cnt,
                "turn_cnt": turn_cnt,
                "correct": correct,
            },
        }
    else:
        qa_res = None

    messages_dict = messages_to_dict(messages)
    os.makedirs("dumps", exist_ok=True)
    with open(f"{output_path}/test_messages_{idx}.jsonl", "w", encoding="utf-8") as f:
        for message in messages_dict:
            f.write(json.dumps(message, ensure_ascii=False) + "\n")

    return qa_res


def worker(args):
    question, truth, idx, output_path = args
    try:
        return test(question, truth, idx, output_path)
    except Exception as e:
        print(f"Error in worker for idx {idx}: {e}")
        return None


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--qa_file", type=str, default="data/query_evolution_results.jsonl")
    parser.add_argument("--num_procs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--output_file", type=str, default="data/test_results.jsonl")
    parser.add_argument("--max_turns", type=int, default=50)
    parser.add_argument("--num_qa", type=int, default=None)
    args = parser.parse_args()

    output_path = f"dumps/{args.output_file.split('/')[-1].split('.')[0]}"
    os.makedirs(output_path, exist_ok=True)

    file_ids = set()
    for fname in os.listdir(output_path):
        # 从文件名中获得id，例如从 test_messages_7036008d-10c3-48c1-9dd8-494cace62846.jsonl 中提取7036008d-10c3-48c1-9dd8-494cace62846
        if fname.startswith("test_messages_") and fname.endswith(".jsonl"):
            file_id = fname[len("test_messages_"):-len(".jsonl")]
            file_ids.add(file_id)

    qa_list = []
    with open(args.qa_file, "r", encoding="utf-8") as f:
        for line in f:
            qa = json.loads(line)
            if qa["idx"] not in file_ids:
                qa_list.append(qa)

            if args.num_qa is not None and len(qa_list) >= args.num_qa:
                break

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
            bar = tqdm(total=total_needed, desc="Testing")
            pending = set()

            def schedule_task():
                idx = get_next_index()
                if idx is None:
                    return None
                qa = qa_list[idx]
                question = qa["question"]
                orig_truth = qa["truth"]
                qa_idx = qa["idx"]
                # 将索引和AsyncResult一起返回，以便失败时能够重新调度
                async_result = pool.apply_async(worker, args=((question, orig_truth, qa_idx, output_path),))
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

    correct_count = 0
    turn_cnt = 0
    with open(args.output_file, "r", encoding="utf-8") as f:
        for line in f:
            qa = json.loads(line)
            run = qa["gpt-oss-120b"]
            if run["correct"]:
                correct_count += 1
            turn_cnt += run["turn_cnt"]
    print(f"Correct count: {correct_count}")
    print(f"Total count: {total_needed}")
    print(f"Accuracy: {correct_count / total_needed}")
    print(f"Average turn count: {turn_cnt / total_needed}")
