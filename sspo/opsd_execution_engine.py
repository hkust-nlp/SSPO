import asyncio
import json
import re
import time

import torch

from rllm.agents.agent import Action, Trajectory
from rllm.agents.utils import (
    convert_messages_to_tokens_and_masks,
    get_recent_assistant_user_messages,
)
from rllm.engine.agent_execution_engine import AsyncAgentExecutionEngine, logger
from rllm.environments.env_utils import (
    compute_mc_return,
    compute_trajectory_reward,
)
from rllm.utils import colorful_print
from tool_feedback_runtime import normalize_tool_feedback


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _parse_tool_arguments(raw_arguments):
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _clean_rollout_answer(text: str) -> str:
    clean_text = str(text or "").strip()
    if "<tool_call>" in clean_text or "</tool_call>" in clean_text:
        return ""
    if "<think>" in clean_text or "</think>" in clean_text:
        think_match = re.match(r"^<think>.*?</think>(.*)$", clean_text, re.DOTALL)
        if think_match is None:
            return ""
        clean_text = think_match.group(1).strip()
        if not clean_text:
            return ""
    return clean_text


def _extract_rollout_answer(trajectory: Trajectory) -> str:
    for step in reversed(trajectory.steps):
        for tool_call in reversed(step.action or []):
            function = tool_call.get("function", {}) or {}
            if function.get("name") != "finish":
                continue
            parsed_args = _parse_tool_arguments(function.get("arguments", {}))
            if not parsed_args:
                continue
            answer = str(parsed_args.get("response") or parsed_args.get("answer") or "").strip()
            if answer:
                return _clean_rollout_answer(answer)
    for step in reversed(trajectory.steps):
        model_response = str(getattr(step, "model_response", "") or "").strip()
        if model_response:
            return _clean_rollout_answer(model_response)
    return ""


def _extract_last_assistant_content(chat_completions: list[dict]) -> str:
    for message in reversed(chat_completions or []):
        if str(message.get("role", "")).strip() == "assistant":
            return str(message.get("content", "") or "").strip()
    return ""


def _collect_tool_feedbacks(trajectory: Trajectory, limit: int = 4) -> list[str]:
    feedbacks: list[str] = []
    allowed_error_types = {
        "tool_parser_exception",
        "missing_tool_call_end",
        "unexpected_tool_call_end",
        "invalid_tool_json",
        "tool_call_not_object",
        "missing_tool_name",
        "missing_tool_arguments",
        "unknown_tool_name",
        "invalid_tool_arguments_json",
        "tool_execution_error",
    }
    for step in trajectory.steps:
        info = getattr(step, "info", {}) or {}
        parse_exception = info.get("tool_parse_exception")
        if isinstance(parse_exception, dict) and str(parse_exception.get("type") or "") in allowed_error_types:
            feedbacks.append(normalize_tool_feedback(parse_exception, include_preview=True))
        for key in ("tool_parse_diagnostics", "tool_errors"):
            raw_errors = info.get(key) or []
            if isinstance(raw_errors, dict):
                raw_errors = [raw_errors]
            for error in raw_errors:
                if isinstance(error, dict) and str(error.get("type") or "") in allowed_error_types:
                    feedbacks.append(normalize_tool_feedback(error, include_preview=True))
    feedbacks = _dedupe_preserve_order([item for item in feedbacks if item])
    return feedbacks[:limit]


class FeedbackAsyncAgentExecutionEngine(AsyncAgentExecutionEngine):
    """
    OPSD-local wrapper that preserves the base rollout behavior while exposing
    trajectory termination metadata in Token mode results.
    """

    def assemble_steps_with_step_ids(self, steps: list[dict]):
        initial_prompt_ids = steps[0]["prompt_ids"]
        accumulated_sequence = initial_prompt_ids.copy()
        response_tokens = []
        response_masks = []
        response_step_ids = []
        is_valid_trajectory = True

        for step_idx, step in enumerate(steps):
            current_prompt_ids = step["prompt_ids"]
            current_completion_ids = step["completion_ids"]

            if step_idx == 0:
                response_tokens.extend(current_completion_ids)
                response_masks.extend([1] * len(current_completion_ids))
                response_step_ids.extend([step_idx] * len(current_completion_ids))
                accumulated_sequence.extend(current_completion_ids)
                continue

            if current_prompt_ids[: len(accumulated_sequence)] != accumulated_sequence:
                prefix = current_prompt_ids[: len(accumulated_sequence)]
                diff_pos = None
                for pos, (expected, actual) in enumerate(zip(accumulated_sequence, prefix, strict=False)):
                    if expected != actual:
                        diff_pos = pos
                        break

                if diff_pos is not None:
                    logger.warning(
                        "When assemble steps, detect the trajectory not accumulative at position %s. "
                        "Expected: %s, Got: %s. Setting response_masks to all 0s. This is likely due to retokenization.",
                        diff_pos,
                        accumulated_sequence[diff_pos : diff_pos + 5],
                        prefix[diff_pos : diff_pos + 5],
                    )
                else:
                    logger.warning(
                        "When assemble steps, detect length mismatch. Expected length: %s, Got length: %s. "
                        "Setting response_masks to all 0s.",
                        len(accumulated_sequence),
                        len(prefix),
                    )
                is_valid_trajectory = False
                break

            env_token_count = len(current_prompt_ids) - len(accumulated_sequence)
            response_tokens.extend(current_prompt_ids[len(accumulated_sequence) :] + current_completion_ids)
            response_masks.extend([0] * env_token_count + [1] * len(current_completion_ids))
            response_step_ids.extend([-1] * env_token_count + [step_idx] * len(current_completion_ids))
            accumulated_sequence = current_prompt_ids + current_completion_ids

        assert len(response_masks) == len(response_tokens)
        assert len(response_step_ids) == len(response_tokens)

        prompt_tokens = torch.tensor(initial_prompt_ids, dtype=torch.long)
        response_tokens = torch.tensor(response_tokens, dtype=torch.long)
        response_masks = torch.tensor(response_masks, dtype=torch.long)
        response_step_ids = torch.tensor(response_step_ids, dtype=torch.long)

        if self.config.rllm.filter_token_mismatch:
            response_masks = response_masks * int(is_valid_trajectory)

        return prompt_tokens, response_tokens, response_masks, response_step_ids, is_valid_trajectory

    async def run_agent_trajectory_async(self, idx, application_id, seed=0, mode="Text", **kwargs):
        agent = self.agents[idx]
        env = self.envs[idx]

        termination_reason = None
        prompt_token_len = 0
        prompt_tokens = []
        response_token_len = 0
        response_tokens = []
        response_masks = []
        total_time = 0.0
        reward_time = None
        llm_time = 0.0
        env_time = 0.0
        reward = 0.0

        episode_steps = []

        loop = asyncio.get_event_loop()
        observation, info = await loop.run_in_executor(self.executor, env.reset)
        info["max_steps"] = self.max_steps

        agent.reset()
        agent.update_from_env(
            observation=observation,
            reward=0.0,
            done=False,
            info=info,
        )
        messages = agent.chat_completions

        token_in_token_out = True
        prompt_ids_stream = None
        if token_in_token_out and self.engine_name == "verl" and self.tokenizer is not None:
            initial_prompt_str = self.chat_parser.parse(messages, add_generation_prompt=True, is_first_msg=True)
            prompt_ids_stream = self.tokenizer.encode(initial_prompt_str, add_special_tokens=False)
            prompt_tokens = prompt_ids_stream
            prompt_token_len = len(prompt_tokens)
        else:
            prompt_tokens, _ = convert_messages_to_tokens_and_masks(
                messages,
                tokenizer=self.tokenizer,
                parser=self.chat_parser,
                contains_first_msg=True,
                contains_generation_msg=True,
            )
            prompt_token_len = len(prompt_tokens)

        if prompt_token_len > self.max_prompt_length:
            agent.reset()
            raise Exception(
                f"Trajectory {idx}: initial prompt length {prompt_token_len} already exceeded "
                f"max_prompt_length {self.max_prompt_length}, retrying"
            )

        for step_idx in range(self.max_steps):
            prompt_messages = agent.chat_completions.copy()

            if not self.enforce_max_prompt_length:
                max_tokens = self.max_response_length - response_token_len
            else:
                max_tokens = self.max_response_length

                if token_in_token_out and prompt_ids_stream is not None:
                    prompt_len = len(prompt_ids_stream)
                else:
                    prompt_str = self.chat_parser.parse(prompt_messages, add_generation_prompt=True, is_first_msg=True)
                    prompt_len = len(self.tokenizer.encode(prompt_str, add_special_tokens=False))

                if prompt_len > self.max_prompt_length:
                    termination_reason = "PROMPT_TRUNCATION"
                    break

            kwargs["max_tokens"] = max_tokens

            start_time = time.time()

            if token_in_token_out and prompt_ids_stream is not None:
                kwargs["prompt_ids"] = prompt_ids_stream

            model_output = await self.get_model_response(prompt_messages, application_id, **kwargs)
            response = model_output.text
            delta_time = time.time() - start_time
            llm_time += delta_time
            total_time += delta_time

            if token_in_token_out and prompt_ids_stream is not None:
                if model_output.prompt_ids is not None and model_output.prompt_ids != prompt_ids_stream:
                    logger.warning(
                        "[token in token out] prompt_ids drift detected (len(exp)=%s, len(got)=%s)."
                        "This should not happen. Please verify rollout engine respects prompt_ids override.",
                        len(prompt_ids_stream),
                        len(model_output.prompt_ids),
                    )

            completion_ids_for_assemble = model_output.completion_ids
            if not (token_in_token_out and prompt_ids_stream is not None):
                try:
                    completion_ids_for_assemble, _ = convert_messages_to_tokens_and_masks(
                        [{"role": "assistant", "content": response}],
                        tokenizer=self.tokenizer,
                        parser=self.chat_parser,
                        contains_first_msg=False,
                        contains_generation_msg=False,
                    )
                except Exception:
                    completion_ids_for_assemble = model_output.completion_ids

            step_prompt_ids = model_output.prompt_ids

            prompt_response_pair = {
                "prompt": self.chat_parser.parse(prompt_messages, add_generation_prompt=True, is_first_msg=True),
                "response": response,
                "prompt_ids": step_prompt_ids,
                "completion_ids": completion_ids_for_assemble,
                "logprobs": model_output.logprobs,
            }
            episode_steps.append(prompt_response_pair)

            action: Action = agent.update_from_model(response)
            action = action.action

            start_time = time.time()

            try:
                next_observation, reward, done, info = await asyncio.wait_for(
                    loop.run_in_executor(self.executor, env.step, action),
                    timeout=(self.trajectory_timeout - total_time),
                )
            except asyncio.TimeoutError:
                termination_reason = "ENV_TIMEOUT"
                if step_idx == 0:
                    colorful_print(
                        f"Warning: Trajectory {idx} completed due to: {termination_reason} before able to perform 1 complete action. "
                        "This might cause unexpected behavior. Consider increasing trajectory timeout limit.\n",
                        "red",
                    )
                reward = 0

                cur_step = agent.get_current_state()
                done = True
                cur_step.done = done
                break

            delta_time = time.time() - start_time
            env_time += delta_time
            total_time += delta_time
            info["max_steps"] = self.max_steps
            info["cur_tokens"] = response_token_len

            agent.update_from_env(
                observation=next_observation,
                reward=reward,
                done=done,
                info=info,
            )

            cur_step = agent.get_current_state()
            cur_step.reward = reward
            cur_step.done = done
            cur_step.info.update(info)

            chat_completions_messages = agent.chat_completions
            assistant_message, env_messages = get_recent_assistant_user_messages(chat_completions_messages)

            assert assistant_message is not None or mode != "Token", (
                "Assistant messages is none when accumulating token trajectories which should be conversations. "
                "This should not happen."
            )
            assert env_messages is not None or mode != "Token", (
                "Environment messages is none when accumulating token trajectories which should be conversations. "
                "This should not happen."
            )

            assistant_msg_tokens, assistant_msg_masks = [], []
            env_msg_tokens, env_msg_masks = [], []
            if assistant_message:
                assistant_msg_tokens, assistant_msg_masks = convert_messages_to_tokens_and_masks(
                    [assistant_message],
                    tokenizer=self.tokenizer,
                    parser=self.chat_parser,
                    contains_first_msg=False,
                    contains_generation_msg=False,
                )
            if env_messages:
                env_msg_tokens, env_msg_masks = convert_messages_to_tokens_and_masks(
                    env_messages,
                    tokenizer=self.tokenizer,
                    parser=self.chat_parser,
                    contains_first_msg=False,
                    contains_generation_msg=True,
                )

            if token_in_token_out and prompt_ids_stream is not None:
                assistant_msg_tokens = completion_ids_for_assemble or []
                assistant_msg_masks = [1] * len(assistant_msg_tokens)
            else:
                if assistant_message:
                    assistant_msg_tokens, assistant_msg_masks = convert_messages_to_tokens_and_masks(
                        [assistant_message],
                        tokenizer=self.tokenizer,
                        parser=self.chat_parser,
                        contains_first_msg=False,
                        contains_generation_msg=False,
                    )

            if env_messages:
                env_msg_tokens, env_msg_masks = convert_messages_to_tokens_and_masks(
                    env_messages,
                    tokenizer=self.tokenizer,
                    parser=self.chat_parser,
                    contains_first_msg=False,
                    contains_generation_msg=True,
                )

            response_token_len += len(assistant_msg_tokens) + len(env_msg_tokens)

            if token_in_token_out and prompt_ids_stream is not None:
                prompt_ids_stream = prompt_ids_stream + list(assistant_msg_tokens)
                if not done:
                    prompt_ids_stream = prompt_ids_stream + list(env_msg_tokens)

            if not self.enforce_max_prompt_length and response_token_len >= self.max_response_length:
                truncation_length = self.max_response_length - response_token_len
                if truncation_length < 0:
                    truncated_response_tokens = (assistant_msg_tokens + env_msg_tokens)[:truncation_length]
                    truncated_response_masks = (assistant_msg_masks + env_msg_masks)[:truncation_length]
                else:
                    truncated_response_tokens = assistant_msg_tokens + env_msg_tokens
                    truncated_response_masks = assistant_msg_masks + env_msg_masks
                response_tokens.extend(truncated_response_tokens)
                response_masks.extend(truncated_response_masks)

                cur_step = agent.get_current_state()
                if response_token_len - len(env_msg_tokens) > self.max_response_length:
                    cur_step.reward = 0.0
                cur_step.done = True
                termination_reason = "TRUNCATION"
                break

            response_tokens.extend(assistant_msg_tokens)
            response_masks.extend(assistant_msg_masks)
            observation = next_observation

            if total_time >= self.trajectory_timeout:
                termination_reason = "TIMEOUT"
                cur_step = agent.get_current_state()
                done = True
                cur_step.done = done
                break

            if done:
                termination_reason = "ENV_DONE"
                break

            response_tokens.extend(env_msg_tokens)
            response_masks.extend(env_msg_masks)

            if step_idx == self.max_steps - 1:
                termination_reason = "MAX_STEPS"

        masked_out = False
        if self.overlong_filter:
            if termination_reason in {"TRUNCATION", "MAX_STEPS", "TIMEOUT"}:
                response_masks = [0] * len(response_masks)
                masked_out = True

        if hasattr(env, "compute_final_reward") and not masked_out:
            cur_step = agent.get_current_state()
            start_time = time.time()
            reward = await loop.run_in_executor(self.executor, env.compute_final_reward)
            reward_time = time.time() - start_time
            cur_step.reward = reward

        await loop.run_in_executor(self.executor, env.close)
        if termination_reason:
            color = "green" if reward > 0 else "yellow"
            colorful_print(
                f"Trajectory {idx} completed due to: {termination_reason}. Reward is {reward}. \n",
                color,
            )
            if masked_out:
                colorful_print(f"Trajectory {idx} is masked out due to overlong filter.", "red")

        trajectory: Trajectory = agent.trajectory
        compute_trajectory_reward(trajectory)
        compute_mc_return(trajectory, gamma=self.gamma)

        if mode == "Text":
            return trajectory
        if mode == "Token":
            prompt_tokens, response_tokens, response_masks, response_step_ids, is_valid_trajectory = self.assemble_steps_with_step_ids(
                episode_steps
            )
            if masked_out:
                response_masks = torch.zeros_like(response_masks)
            rollout_answer = _extract_rollout_answer(trajectory)
            tool_feedbacks = _collect_tool_feedbacks(trajectory)
            last_assistant_content = _extract_last_assistant_content(agent.chat_completions)
            token_result = {
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "response_masks": response_masks,
                "response_step_ids": response_step_ids,
                "trajectory_reward": trajectory.reward,
                "idx": env.idx,
                "chat_completions": agent.chat_completions,
                "rollout_answer": rollout_answer,
                "last_assistant_content": last_assistant_content,
                "tool_feedbacks": tool_feedbacks,
                "termination_reason": termination_reason,
                "masked_out": masked_out,
                "max_steps": self.max_steps,
                "max_response_length": self.max_response_length,
                "max_prompt_length": self.max_prompt_length,
                "metrics": {
                    "steps": len(trajectory.steps),
                    "reward_time": reward_time,
                    "env_time": env_time,
                    "llm_time": llm_time,
                    "total_time": total_time,
                    "token_mismatch": 0.0 if is_valid_trajectory else 1.0,
                },
            }
            return token_result
        if mode == "Conversation":
            return agent.chat_completions
        if mode == "Step":
            return {
                "steps": episode_steps,
                "trajectory_reward": trajectory.reward,
                "idx": env.idx,
                "mc_returns": [step.mc_return for step in trajectory.steps][: len(episode_steps)],
                "termination_reason": termination_reason,
            }
        raise ValueError(f"Mode {mode} not supported")
