import copy
import json
import queue
import re
import threading
import uuid
from typing import Any

from rllm.agents.agent import Action, Step
from rllm.agents.tool_agent import ToolAgent
from rllm.environments.tools.tool_env import ToolEnvironment

PARSE_FEEDBACK_TOOL_NAME = "__tool_parse_feedback__"


def _truncate(text: str, limit: int = 200) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + "...(truncated)"


def _compact_preview(text: str, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _extract_quoted_token(message: str) -> str | None:
    match = re.search(r"'([^']+)'", message)
    if match:
        return match.group(1)
    return None


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def normalize_tool_feedback(error: dict[str, Any], include_preview: bool = False) -> str:
    tool_name = str(error.get("tool_name") or "").strip()
    err_type = str(error.get("type") or "").strip()
    message = str(error.get("message") or "").strip()
    arguments_preview = str(error.get("arguments_preview") or error.get("raw_preview") or "").strip()

    target = f"{tool_name} call" if tool_name else "tool call"
    normalized_reason = "it failed."

    if err_type == "invalid_tool_arguments_json":
        normalized_reason = "the arguments were not valid JSON."
    elif err_type == "missing_tool_call_end":
        normalized_reason = "it was incomplete because the closing </tool_call> tag was missing."
    elif err_type == "unexpected_tool_call_end":
        normalized_reason = "it included a closing </tool_call> tag without a matching opening tag."
    elif err_type == "invalid_tool_json":
        normalized_reason = "it was not valid JSON."
    elif err_type == "tool_call_not_object":
        normalized_reason = "it must be a JSON object."
    elif err_type == "missing_tool_name":
        normalized_reason = "it was missing the tool name."
    elif err_type == "missing_tool_arguments":
        normalized_reason = "it was missing the arguments field."
    elif err_type == "unknown_tool_name":
        unknown_tool_name = str(error.get("tool_name") or "").strip()
        if unknown_tool_name:
            normalized_reason = f"it used an unknown tool name '{unknown_tool_name}'."
        else:
            normalized_reason = "it used an unknown tool name."
    elif err_type == "tool_parser_exception":
        normalized_reason = "it could not be parsed as a valid tool call."
    elif err_type == "tool_execution_error":
        lowered = message.lower()
        quoted = _extract_quoted_token(message)
        if "unexpected keyword argument" in lowered:
            if quoted:
                normalized_reason = f"it used an unsupported argument '{quoted}'."
            else:
                normalized_reason = "it used an unsupported argument."
        elif "missing 1 required positional argument" in lowered or "required positional argument" in lowered:
            if quoted:
                normalized_reason = f"it was missing the required argument '{quoted}'."
            else:
                normalized_reason = "it was missing a required argument."
        elif "multiple values for argument" in lowered:
            if quoted:
                normalized_reason = f"it passed multiple values for '{quoted}'."
            else:
                normalized_reason = "it passed the same argument more than once."
        elif "got an unexpected keyword" in lowered:
            normalized_reason = "it used an unsupported argument."
        else:
            normalized_reason = "it failed during execution."

    if include_preview and arguments_preview:
        preview = _compact_preview(arguments_preview)
        return f"Your previous {target} failed near {preview}: {normalized_reason}"
    return f"Your previous {target} failed: {normalized_reason}"


def normalize_truncation_feedback(
    termination_reason: str,
    max_steps: int = 100,
    max_response_length: int = 131072,
) -> str:
    reason = str(termination_reason or "").strip().upper()

    if reason == "MAX_STEPS":
        return (
            f"Your previous attempt was truncated because it exceeded the {max_steps}-step limit. "
            "Use a shorter path, keep the reasoning concise, and reduce unnecessary tool calls."
        )
    if reason == "TRUNCATION":
        token_limit = f"{max_response_length // 1024}k" if max_response_length % 1024 == 0 else str(max_response_length)
        return (
            f"Your previous attempt was truncated because the output sequence exceeded the {token_limit} token limit. "
            "Keep the reasoning concise and reduce unnecessary tool calls."
        )
    if reason == "PROMPT_TRUNCATION":
        return (
            "Your previous attempt was truncated because the running context became too long. "
            "Keep the path shorter, avoid repeating prior reasoning, and reduce unnecessary tool calls."
        )
    if reason in {"TIMEOUT", "ENV_TIMEOUT"}:
        return (
            "Your previous attempt did not finish within the time limit. "
            "Use a shorter path, keep the reasoning concise, and reduce unnecessary tool calls."
        )
    return (
        "Your previous attempt did not complete successfully. "
        "Keep the reasoning concise and reduce unnecessary tool calls."
    )


def _format_parse_feedback_output(errors: list[dict[str, Any]]) -> str:
    normalized = []
    for error in errors:
        if isinstance(error, dict):
            normalized.append(normalize_tool_feedback(error, include_preview=True))
    normalized = _dedupe_preserve_order([item for item in normalized if item])

    if not normalized:
        return (
            "Your previous tool call could not be parsed. "
            "Please output either a valid <tool_call> JSON object or a normal final answer."
        )

    lines = normalized[:3]
    lines.append("Please try again with a valid <tool_call> JSON object, or give a normal final answer if no tool is needed.")
    return "\n".join(lines)


def _parse_tool_call_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        parsed_arguments = json.loads(raw_arguments)
        if isinstance(parsed_arguments, dict):
            return parsed_arguments
        raise TypeError("tool arguments must decode to a JSON object")
    raise TypeError("tool arguments must be a JSON string or object")


def _extract_qwen_tool_call_blocks(response: str) -> tuple[list[str], list[dict[str, Any]]]:
    begin = "<tool_call>"
    end = "</tool_call>"
    blocks: list[str] = []
    diagnostics: list[dict[str, Any]] = []
    pos = 0

    while True:
        start = response.find(begin, pos)
        if start == -1:
            break
        start_content = start + len(begin)
        stop = response.find(end, start_content)
        if stop == -1:
            diagnostics.append(
                {
                    "stage": "parse",
                    "type": "missing_tool_call_end",
                    "message": "Found '<tool_call>' without a matching '</tool_call>'.",
                    "raw_preview": _truncate(response[start:]),
                }
            )
            break
        blocks.append(response[start_content:stop].strip())
        pos = stop + len(end)

    if end in response and begin not in response:
        diagnostics.append(
            {
                "stage": "parse",
                "type": "unexpected_tool_call_end",
                "message": "Found '</tool_call>' without a preceding '<tool_call>'.",
                "raw_preview": _truncate(response),
            }
        )

    return blocks, diagnostics


def _diagnose_qwen_tool_response(response: str) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    blocks, structural_diags = _extract_qwen_tool_call_blocks(response)
    diagnostics.extend(structural_diags)

    for i, block in enumerate(blocks):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as exc:
            diagnostics.append(
                {
                    "stage": "parse",
                    "type": "invalid_tool_json",
                    "message": f"Tool call block {i} is not valid JSON: {exc}",
                    "raw_preview": _truncate(block),
                }
            )
            continue

        if not isinstance(payload, dict):
            diagnostics.append(
                {
                    "stage": "parse",
                    "type": "tool_call_not_object",
                    "message": f"Tool call block {i} must be a JSON object.",
                    "raw_preview": _truncate(block),
                }
            )
            continue

        if "name" not in payload:
            diagnostics.append(
                {
                    "stage": "parse",
                    "type": "missing_tool_name",
                    "message": f"Tool call block {i} is missing the 'name' field.",
                    "raw_preview": _truncate(block),
                }
            )

        if "arguments" not in payload:
            diagnostics.append(
                {
                    "stage": "parse",
                    "type": "missing_tool_arguments",
                    "message": f"Tool call block {i} is missing the 'arguments' field.",
                    "raw_preview": _truncate(block),
                }
            )

    return diagnostics


class FeedbackToolAgent(ToolAgent):
    def update_from_model(self, response: str, **kwargs) -> Action:
        tool_calls_dict: list[dict[str, Any]] = []
        assistant_content = response
        parser_diagnostics = _diagnose_qwen_tool_response(response)
        parse_exception: dict[str, Any] | None = None

        try:
            tool_calls = self.tool_parser.parse(response)
            tool_calls_dict = [
                {
                    "id": str(uuid.uuid4()),
                    "type": "function",
                    "function": tool_call.to_dict(),
                }
                for tool_call in tool_calls
            ]
        except Exception as exc:
            parse_exception = {
                "stage": "parse",
                "type": "tool_parser_exception",
                "message": f"{type(exc).__name__}: {exc}",
                "raw_preview": _truncate(response),
            }
            tool_calls_dict = []

        assistant_message = {"role": "assistant", "content": assistant_content}
        if len(tool_calls_dict) > 0:
            for call in tool_calls_dict:
                if isinstance(call.get("function", {}).get("arguments"), dict):
                    call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
                tool_name = call.get("function", {}).get("name", "")
                if tool_name not in self.tools.tool_map:
                    parser_diagnostics.append(
                        {
                            "stage": "parse",
                            "type": "unknown_tool_name",
                            "message": f"Unknown tool name: {tool_name}",
                            "tool_name": tool_name,
                        }
                    )
        else:
            tool_calls_dict = [
                {
                    "id": str(uuid.uuid4()),
                    "type": "function",
                    "function": {
                        "name": "finish",
                        "arguments": {
                            "response": assistant_content,
                        },
                    },
                },
            ]

        self.messages.append(assistant_message)

        new_step = Step(
            chat_completions=copy.deepcopy(self.chat_completions),
            action=tool_calls_dict,
            model_response=response,
            observation=self.current_observation,
        )
        if parse_exception is not None:
            new_step.info["tool_parse_exception"] = parse_exception
        if parser_diagnostics:
            new_step.info["tool_parse_diagnostics"] = parser_diagnostics
        new_step.info["parsed_tool_call_count"] = sum(
            1
            for call in tool_calls_dict
            if call.get("function", {}).get("name") not in {"finish", PARSE_FEEDBACK_TOOL_NAME}
        )
        self._trajectory.steps.append(new_step)

        return Action(action=tool_calls_dict)


class FeedbackToolEnvironment(ToolEnvironment):
    def step(self, action: list[dict] | str | dict):
        if action is None:
            action = []

        if isinstance(action, dict):
            action = [action]
        self.step_count += 1

        reward = 0
        done = self.step_count >= self.max_steps or isinstance(action, str)
        if isinstance(action, list) and action:
            for tool_call in action:
                if tool_call.get("function", {}).get("name") == "finish":
                    done = True
                    break

        if done:
            if isinstance(action, str):
                llm_response = action
            elif isinstance(action, list):
                finish_action = None
                for tool_call in action:
                    if tool_call.get("function", {}).get("name") == "finish":
                        finish_action = tool_call
                        break
                if finish_action:
                    arguments = finish_action.get("function", {}).get("arguments", {})
                    llm_response = arguments.get("response", "")
                else:
                    llm_response = str(action)

            task_info = self.task if self.task is not None else {}
            reward_output = self.reward_fn(task_info=task_info, action=llm_response)
            return {}, reward_output.reward, done, {"response": action, "metadata": reward_output.metadata, "is_correct": reward_output.is_correct}

        tool_calls = action
        assert isinstance(tool_calls, list)
        tool_outputs, tool_errors = self._execute_tool_calls_with_feedback(tool_calls)
        next_obs = {"tool_outputs": tool_outputs}

        info = {
            "response": action,
            "metadata": {},
        }
        if tool_errors:
            info["tool_errors"] = tool_errors
        return next_obs, reward, done, info

    def _execute_tool_calls_with_feedback(self, tool_calls: list[dict[Any, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
        tool_outputs: dict[str, str] = {}
        tool_errors: list[dict[str, Any]] = []
        output_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        error_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        threads: list[threading.Thread] = []

        def execute_tool(tool_call: dict[str, Any]) -> None:
            tool_call_id = tool_call.get("id", str(uuid.uuid4()))
            function = tool_call.get("function", {}) or {}
            tool_name = function.get("name", "")
            raw_arguments = function.get("arguments", "")

            if tool_name == PARSE_FEEDBACK_TOOL_NAME:
                errors: list[dict[str, Any]] = []
                if isinstance(raw_arguments, dict):
                    maybe_errors = raw_arguments.get("errors", [])
                    if isinstance(maybe_errors, list):
                        errors = [err for err in maybe_errors if isinstance(err, dict)]
                elif isinstance(raw_arguments, str):
                    try:
                        parsed_arguments = json.loads(raw_arguments)
                    except Exception:
                        parsed_arguments = {}
                    maybe_errors = parsed_arguments.get("errors", []) if isinstance(parsed_arguments, dict) else []
                    if isinstance(maybe_errors, list):
                        errors = [err for err in maybe_errors if isinstance(err, dict)]
                output_queue.put((tool_call_id, _format_parse_feedback_output(errors)))
                return

            try:
                tool_args = _parse_tool_call_arguments(raw_arguments)
            except Exception as exc:
                error_queue.put(
                    {
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "stage": "arguments_json",
                        "type": "invalid_tool_arguments_json",
                        "message": f"{type(exc).__name__}: {exc}",
                        "arguments_preview": _truncate(raw_arguments),
                    }
                )
                output_queue.put((tool_call_id, f"Tool argument error for {tool_name}: {type(exc).__name__}: {exc}"))
                return

            try:
                tool_output = self.tools(tool_name=tool_name, **tool_args)
                tool_output_str = tool_output.to_string()
                output_queue.put((tool_call_id, tool_output_str))
            except Exception as exc:
                error_queue.put(
                    {
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "stage": "execution",
                        "type": "tool_execution_error",
                        "message": f"{type(exc).__name__}: {exc}",
                        "arguments_preview": _truncate(json.dumps(tool_args, ensure_ascii=False)),
                    }
                )
                output_queue.put((tool_call_id, f"Tool execution error for {tool_name}: {type(exc).__name__}: {exc}"))

        for tool_call in tool_calls:
            thread = threading.Thread(target=execute_tool, args=(tool_call,))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        while not output_queue.empty():
            tool_call_id, output_str = output_queue.get()
            tool_outputs[tool_call_id] = output_str

        while not error_queue.empty():
            tool_errors.append(error_queue.get())

        return tool_outputs, tool_errors
