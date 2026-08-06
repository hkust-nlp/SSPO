import sys
sys.path = ["./"] + sys.path
import requests
from typing import List, Dict
from openai import OpenAI
import time
import random

from config import GLOBAL_CONFIG


def milestone_start(subgoal: str) -> str:
    return f"The next sub-goal is: {subgoal}"

def milestone_end(conclusion: str) -> str:
    return f"The conclusion of the current sub-goal is: {conclusion}"


def judge(question, answer: str, truth: str) -> bool:
    client = OpenAI(
        api_key=GLOBAL_CONFIG["OPENAI_API_KEY"],
        base_url=GLOBAL_CONFIG["OPENAI_BASE_URL"],
        timeout=60.0
    )
    model = GLOBAL_CONFIG["judge_model"]
    messages = [
        {"role": "user", "content": f"""You are an impartial and extremely strict evaluator.

Your task is to decide whether the Candidate Answer conveys the same factual meaning as the Ground Truth, regardless of phrasing or length.

Question:
{question}

Ground Truth:
{truth}

Candidate Answer:
{answer}

Evaluation rules:
    1. Judge only factual and semantic equivalence, not writing style.
    2. Minor rephrasing, additional context, or different order is acceptable as long as nothing contradicts the Ground Truth.
    3. If the Candidate Answer contains any factual error, contradiction, missing essential information, or adds unverifiable claims, the result must be NO.
    4. If the Candidate Answer is a paraphrase that preserves the full meaning, output YES.
    5. Do not guess or fill in missing information. Base the decision strictly on the given text.

After reasoning, output exactly one token: YES or NO."""}
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=500,
        extra_body={
            "reasoning": {"enabled": True}
        }
    )
    return "yes" in response.choices[0].message.content.lower()


def search(queries: list[str], num_results: int = 10, max_retries: int = 3) -> List[Dict[str, str]]:
    api_key = GLOBAL_CONFIG["SERPER_API_KEY"]
    
    url = GLOBAL_CONFIG["search_url"]
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json"
    }
    
    all_results = []
    
    for query in queries:
        # Ensure query is a string and not empty
        if not query or not isinstance(query, str):
            continue
            
        payload = {"q": query, "num": num_results}
        
        last_error = None
        success = False
        
        # Retry loop
        for attempt in range(max_retries + 1):
            if attempt > 0:
                time.sleep(random.uniform(1, 5))

            try:
                response = requests.post(url, json=payload, headers=headers, timeout=30)
                
                # Check for 400 error and log response details
                if response.status_code == 400:
                    error_detail = response.text
                    last_error = {
                        "error": True,
                        "message": f"Error searching for '{query}': 400 Bad Request - {error_detail}"
                    }
                    if attempt < max_retries:
                        print(f"\033[33mAttempt {attempt + 1} failed for '{query}': 400 Bad Request. Retrying...\033[0m")
                        continue
                    else:
                        break
                    
                response.raise_for_status()
                
                data = response.json()
                organic_results = data.get("organic", [])
                
                for result in organic_results:
                    all_results.append({
                        "title": result.get("title", ""),
                        "url": result.get("link", ""),
                        "snippet": result.get("snippet", ""),
                        "error": False
                    })
                
                success = True
                break  # Success, exit retry loop
            
            except requests.exceptions.HTTPError as e:
                last_error = {
                    "error": True,
                    "message": f"Error searching for '{query}': {e.response.text if hasattr(e, 'response') and hasattr(e.response, 'text') else str(e)}"
                }
                if attempt < max_retries:
                    print(f"\033[33mHTTP error searching for '{query}' (attempt {attempt + 1}/{max_retries + 1}): {e}. Retrying...\033[0m")
                    if hasattr(e, 'response') and hasattr(e.response, 'text'):
                        print(f"\033[33mResponse: {e.response.text}\033[0m")
                else:
                    print(f"\033[31mHTTP error searching for '{query}' after {max_retries + 1} attempts: {e}\033[0m")
                    if hasattr(e, 'response') and hasattr(e.response, 'text'):
                        print(f"\033[31mResponse: {e.response.text}\033[0m")
                continue
            except requests.exceptions.RequestException as e:
                last_error = {
                    "error": True,
                    "message": f"Error searching for '{query}': {e}"
                }
                if attempt < max_retries:
                    print(f"\033[33mSearching for '{query}' (attempt {attempt + 1}/{max_retries + 1}): {e}. Retrying...\033[0m")
                else:
                    print(f"\033[31mError searching for '{query}' after {max_retries + 1} attempts: {e}\033[0m")
                continue
        
        # If all retries failed, add error to results
        if not success and last_error:
            all_results.append(last_error)
    
    return all_results


def jina_read(url: str, max_retries: int = 3) -> str:
    api_url = f"https://r.jina.ai/{url}"
    headers = {
        "Authorization": f"Bearer {GLOBAL_CONFIG['jina_api_key']}",
    }
    params = {
        "q": url
    }
    last_error = None
    for attempt in range(max_retries + 1):
        if attempt > 0:
            time.sleep(random.uniform(1, 5))
        try:
            response = requests.get(api_url, headers=headers, params=params, timeout=20)
            response.raise_for_status()
            return response.text
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries:
                print(f"\033[33mJina read error for '{url}' (attempt {attempt + 1}/{max_retries + 1}): {e}. Retrying...\033[0m")
            else:
                print(f"\033[31mJina read error for '{url}' after {max_retries + 1} attempts: {e}\033[0m")
    return f"[Jina read error] {last_error}"


def browse(url: str, query: str, max_retries: int = 2) -> str:


    # text = browse_with_browser(url)

    # if "[Browser fetch error]" in text or "[PDF download error]" in text:
    #     return text
    # elif len(text) > 8000:
    #     text = text[:20000] + "..."



    # soup = BeautifulSoup(text, "html.parser")
    # for script in soup(["script", "style", "noscript"]):
    #     script.decompose()
    # text = soup.get_text(separator="\n")
    # text = "\n".join([line.strip() for line in text.splitlines() if line.strip()])

    text = jina_read(url)

    if len(text) > 30000:
        text = text[:30000] + "... [TO LONG, NOT SHOWN]"
    
    # Retry logic for LLM API call
    for attempt in range(max_retries + 1):
        try:
            client = OpenAI(
                api_key=GLOBAL_CONFIG["OPENAI_API_KEY"],
                base_url=GLOBAL_CONFIG["OPENAI_BASE_URL"],
                timeout=60.0
            )
            
            model = GLOBAL_CONFIG["browse_model"]
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers questions based on provided webpage content. Provide concise and accurate answers."
                },
                {
                    "role": "user",
                    "content": f"Based on the following webpage content from {url}, extract the information about {query} from its content:\n{text}"
                }
            ]
            
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            answer = response.choices[0].message.content
            return answer
        
        except Exception as e:
            if attempt < max_retries:
                print(f"\033[33mUsing LLM to answer query (attempt {attempt + 1}/{max_retries + 1}): {e}. Retrying...\033[0m")
                continue
            else:
                print(f"\033[31mError using LLM to answer query after {max_retries + 1} attempts: {str(e)}\033[0m")
                return f"Error using LLM to answer query after {max_retries + 1} attempts: {str(e)}"


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Web search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "description": "The queries will be sent to Google via Serper API. You will get the brief search results with (title, url, snippet)s for each query.",
                        "items": {
                            "type": "string"
                        }
                    },
                },
                "required": ["queries"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "browse",
            "description": " Explore specific information in a url.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The url will be browsed, and the content will be sent to a Large Language Model (LLM) as the based information to answer a query."
                    },
                    "query": {
                        "type": "string",
                        "description": "The query to this url content. You will get an answer by another LLM."
                    }
                },
                "required": ["url", "query"]
            }
        }
    }
]

TEST_TOOL_SCHEMA = TOOL_SCHEMA + [
    {
        "type": "function",
        "function": {
            "name": "milestone_start",
            "description": (
                "Declare the next sub-goal (milestone) before taking any further steps. "
                "Return only a short, action-oriented description of the sub-goal. "
                "Do NOT include reasoning, evidence, tool plans, or the final answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subgoal": {
                        "type": "string",
                        "description": (
                            "A concise, action-oriented sub-goal to be completed next "
                            "(preferably a single sentence)."
                        )
                    }
                },
                "required": ["subgoal"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "milestone_end",
            "description": (
                "Declare completion of the current sub-goal (milestone). "
                "Return only a short statement of the achieved conclusion/outcome. "
                "Do NOT include reasoning, evidence, tool plans, or the final answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conclusion": {
                        "type": "string",
                        "description": (
                            "A concise statement of what was concluded/obtained for the "
                            "completed sub-goal (preferably a single sentence)."
                        )
                    }
                },
                "required": ["conclusion"]
            }
        }
    }
]



TOOL_MAPPING = {"search": search, "browse": browse, "milestone_start": milestone_start, "milestone_end": milestone_end}

if __name__ == "__main__":
    # print(search(["Asymmetric Verification"]))
    # print(browse("https://bssa.org.uk/bssa_articles/the-discovery-of-stainless-steel/", "stainless-steel"))
    # print(jina_read("https://bssa.org.uk/bssa_articles/the-discovery-of-stainless-steel/"))
    print(judge("What is the Half Moon?", "The Half Moon is a restaurant in London.", "a restaurant in London."))