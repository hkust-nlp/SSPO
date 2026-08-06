import asyncio
import json
import math
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import reduce
from pprint import pprint
from queue import Queue
from threading import Thread

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import compute_timing_metrics
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    ResourcePoolManager,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.utils import Role, WorkerType
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics

from opsd_execution_engine import FeedbackAsyncAgentExecutionEngine


def _compute_error_step_weights_row(
    teacher_log_prob: torch.Tensor,
    old_log_probs: torch.Tensor,
    assistant_mask: torch.Tensor,
    step_ids: torch.Tensor,
    beta: float,
    clip_lower: float,
    clip_upper: float,
    adv_sign: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_weights = torch.ones_like(old_log_probs, dtype=torch.float32)
    valid_step_ids = torch.unique(step_ids[assistant_mask])
    valid_step_ids = valid_step_ids[valid_step_ids >= 0].sort().values
    if valid_step_ids.numel() == 0:
        empty = torch.empty(0, dtype=torch.float32, device=old_log_probs.device)
        return row_weights, empty, empty

    step_supports = []
    step_weights = []
    signed_beta = old_log_probs.new_tensor(adv_sign * float(beta), dtype=torch.float32)
    for step_id in valid_step_ids:
        token_mask = assistant_mask & (step_ids == step_id)
        step_support = (teacher_log_prob[token_mask] - old_log_probs[token_mask]).float().mean()
        step_weight = torch.exp(signed_beta * step_support).clamp_(min=clip_lower, max=clip_upper)
        step_supports.append(step_support)
        step_weights.append(step_weight)
        row_weights[token_mask] = step_weight

    return row_weights, torch.stack(step_supports), torch.stack(step_weights)


class AgentOPSDTrainer(RayPPOTrainer):
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        reward_fn=None,
        val_reward_fn=None,
        env_class=None,
        agent_class=None,
        env_args=None,
        agent_args=None,
    ):
        super().__init__(config=config, tokenizer=tokenizer, role_worker_mapping=role_worker_mapping, resource_pool_manager=resource_pool_manager, ray_worker_group_cls=ray_worker_group_cls, reward_fn=reward_fn, val_reward_fn=val_reward_fn)
        self.env_class = env_class
        self.agent_class = agent_class
        self.env_args = env_args or {}
        self.agent_args = agent_args or {}
        self.ref_in_actor = bool(self.config.opsd.enable) or self.ref_in_actor
        self.use_critic = False

        assert self.config.actor_rollout_ref.hybrid_engine, "Only hybrid engine is supported"
        assert self.config.actor_rollout_ref.rollout.mode == "async", "Only async rollout mode is supported"

        if self.config.rllm.stepwise_advantage.enable:
            raise NotImplementedError("workspace/opsd++v2 owns step-level process advantages internally; rllm.stepwise_advantage must stay disabled")

        teacher_reinit_interval = int(self.config.opsd.get("teacher_reinit_interval", 0))
        if teacher_reinit_interval < 0:
            raise ValueError("opsd.teacher_reinit_interval must be greater than or equal to 0")
        step_beta = float(self.config.opsd.get("step_beta", 1.0))
        step_clip_eps = float(self.config.opsd.get("step_clip_eps", 0.2))
        if step_beta < 0.0:
            raise ValueError("opsd.step_beta must be greater than or equal to 0")
        if not 0.0 <= step_clip_eps < 1.0:
            raise ValueError("opsd.step_clip_eps must be in [0, 1)")

        print("Using OPSD++v2: GRPO outcome advantages for correct trajectories and teacher step weights for wrong trajectories")

    def _get_full_agent_args(self) -> dict:
        full_agent_args = dict(self.config.rllm.agent.get("agent_args", {}))
        full_agent_args.update(self.agent_args)
        return full_agent_args

    def init_workers(self):
        super().init_workers()
        if self.use_reference_policy and self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        engine_args = OmegaConf.to_container(self.config.rllm.agent.get("engine_args", {})) or {}
        n_parallel_agents = engine_args.pop("n_parallel_agents", None) or self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
        print(f"n_parallel_agents: {n_parallel_agents}")

        self.agent_execution_engine = FeedbackAsyncAgentExecutionEngine(
            rollout_engine=self.async_rollout_manager,
            config=self.config,
            engine_name="verl",
            tokenizer=self.tokenizer,
            model_path=self.config.actor_rollout_ref.model.path,
            max_steps=self.config.rllm.agent.max_steps,
            max_response_length=self.config.data.max_response_length,
            max_prompt_length=self.config.data.max_prompt_length,
            agent_class=self.agent_class,
            agent_args=self.agent_args,
            env_class=self.env_class,
            env_args=self.env_args,
            enforce_max_prompt_length=self.config.rllm.stepwise_advantage.enable,
            trajectory_timeout=self.config.rllm.agent.trajectory_timeout,
            overlong_filter=self.config.rllm.agent.get("overlong_filter", False),
            disable_thinking=self.config.rllm.disable_thinking,
            n_parallel_agents=n_parallel_agents,
            **engine_args,
        )

        self.chat_parser = self.agent_execution_engine.chat_parser
        seed_agent = self.agent_class(**self._get_full_agent_args())
        self.teacher_prefix_messages = deepcopy(seed_agent.chat_completions)

    def init_envs_and_agents(self, batch):
        """
        Initialize environment depending on env_class with the necessary extra_info, also set uid of the batch.
        """
        assert self.agent_class is not None and self.env_class is not None, "Agent and environment classes must be provided"
        env_args = batch.non_tensor_batch["extra_info"].tolist()

        full_agent_args = self._get_full_agent_args()
        base_env_args = dict(self.config.rllm.env.get("env_args", {})) | self.env_args

        def _create_env(i):
            if isinstance(env_args[i], str):
                env_args[i] = json.loads(env_args[i])
            return i, self.env_class.from_dict({**env_args[i], **base_env_args})

        def _create_agent(i):
            return i, self.agent_class(**full_agent_args)

        # Create environments in parallel while preserving order
        envs = [None] * len(env_args)
        with ThreadPoolExecutor(max_workers=64) as executor:
            env_futures = [executor.submit(_create_env, i) for i in range(len(env_args))]
            for future in as_completed(env_futures):
                idx, env = future.result()
                envs[idx] = env

        # Create agents in parallel while preserving order
        agents = [None] * len(envs)
        with ThreadPoolExecutor(max_workers=64) as executor:
            agent_futures = [executor.submit(_create_agent, i) for i in range(len(envs))]
            for future in as_completed(agent_futures):
                idx, agent = future.result()
                agents[idx] = agent
        self.agent_execution_engine.update_envs_and_agents(envs, agents)
        return envs

    def _normalize_extra_info(self, extra_info):
        if isinstance(extra_info, bytes):
            extra_info = extra_info.decode("utf-8")
        if isinstance(extra_info, str):
            extra_info = json.loads(extra_info)
        if isinstance(extra_info, np.ndarray):
            extra_info = extra_info.item()
        if not isinstance(extra_info, dict):
            raise TypeError(f"Unsupported extra_info type: {type(extra_info)}")
        return extra_info

    def _normalize_non_tensor_value(self, value):
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return value.item()
            return value.tolist()
        return value

    def _build_teacher_user_content(
        self,
        extra_info: dict,
        rollout_answer: str,
    ) -> str:
        question = str(extra_info.get("question", "")).strip()
        evidence_list = extra_info.get("evidence_list") or []

        lines = [f"Question: {question}", "", "The following is feedback from your earlier attempt:"]
        rollout_answer = str(rollout_answer or "").strip()
        if rollout_answer:
            lines.append(
                f"You previously attempted to obtain the answer {rollout_answer}. "
                "The following evidence anchors may help you verify or improve it:"
            )
        else:
            lines.append("Your previous attempt did not obtain an answer. The following are some evidence anchors that may help you:")

        for anchor in evidence_list:
            if isinstance(anchor, str):
                anchor = json.loads(anchor)
            source_title = str(anchor.get("source_title") or anchor.get("source_url") or "unknown source").strip()
            explanation = str(anchor.get("explanation", "")).strip()
            if explanation:
                lines.append(f"- {source_title}: {explanation}")
            else:
                lines.append(f"- {source_title}")
        lines.extend(
            [
                "[IMPORTANT]: Do not answer directly from the anchors.",
                "",
            ]
        )

        lines.extend(["Correctly solve the original question:"])
        return "\n".join(lines)

    def _build_teacher_batch(self, batch: DataProto) -> DataProto:
        from verl.utils.torch_functional import pad_sequence_to_length

        prompt_tensors = []
        extra_infos = batch.non_tensor_batch["extra_info"]
        rollout_answers = batch.non_tensor_batch.get("rollout_answers")

        for i, extra_info in enumerate(extra_infos):
            normalized_info = self._normalize_extra_info(extra_info)
            rollout_answer = ""
            if rollout_answers is not None:
                rollout_answer = str(self._normalize_non_tensor_value(rollout_answers[i]) or "").strip()

            teacher_messages = deepcopy(self.teacher_prefix_messages)
            teacher_messages.append(
                {
                    "role": "user",
                    "content": self._build_teacher_user_content(
                        normalized_info,
                        rollout_answer=rollout_answer,
                    ),
                }
            )
            teacher_prompt = self.chat_parser.parse(
                teacher_messages,
                add_generation_prompt=True,
                is_first_msg=True,
            )
            prompt_ids = self.tokenizer.encode(teacher_prompt, add_special_tokens=False)
            prompt_tensors.append(torch.tensor(prompt_ids, dtype=torch.long))

        max_prompt_length = self.config.data.max_prompt_length
        prompts_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(prompt_ids, dims=[0]) for prompt_ids in prompt_tensors],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(dims=[1])
        prompts_batch = pad_sequence_to_length(
            prompts_batch,
            max_prompt_length,
            self.tokenizer.pad_token_id,
            left_pad=True,
        )
        prompts_batch = prompts_batch[:, -max_prompt_length:]

        response_batch = batch.batch["responses"]
        response_attention_mask = batch.batch["attention_mask"][:, -response_batch.shape[1] :].long()

        prompt_lengths = torch.as_tensor([len(prompt_ids) for prompt_ids in prompt_tensors]).clamp_(
            min=0, max=max_prompt_length
        )
        prompt_pos = torch.arange(max_prompt_length).unsqueeze(0)
        prompt_mask = prompt_pos >= (max_prompt_length - prompt_lengths.unsqueeze(1))
        attention_mask = torch.cat([prompt_mask.long(), response_attention_mask], dim=1)
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

        return DataProto.from_dict(
            tensors={
                "input_ids": torch.cat([prompts_batch, response_batch], dim=1),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "responses": response_batch,
                "prompts": prompts_batch,
                "response_mask": batch.batch["response_mask"],
            }
        )

    def _compute_teacher_outputs(self, batch: DataProto) -> tuple[dict[str, torch.Tensor], dict]:
        old_log_probs = batch.batch["old_log_probs"]
        teacher_log_prob = torch.zeros_like(old_log_probs, dtype=torch.float32)
        correct_mask = batch.batch["opsd_correct_mask"].detach().cpu().bool()
        trainable_mask = batch.batch["response_mask"].detach().cpu().bool().any(dim=-1)
        wrong_mask = (~correct_mask) & trainable_mask

        traj_masked_out = batch.non_tensor_batch.get("traj_masked_out")
        if traj_masked_out is not None:
            masked_out = torch.as_tensor(
                [bool(self._normalize_non_tensor_value(value)) for value in traj_masked_out],
                dtype=torch.bool,
            )
            wrong_mask &= ~masked_out

        wrong_indices = torch.nonzero(wrong_mask, as_tuple=False).flatten()
        metrics = {
            "opsd/teacher_forward_count": float(wrong_indices.numel()),
            "opsd/teacher_forward_frac": float(wrong_indices.numel()) / max(len(batch), 1),
        }
        if wrong_indices.numel() == 0:
            return {"teacher_log_prob": teacher_log_prob}, metrics

        teacher_batch = self._build_teacher_batch(batch.select_idxs(wrong_indices.numpy()))
        ref_worker_group = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
        teacher_batch_divisor = self._get_ref_logprob_dp_size(ref_worker_group)
        teacher_batch, teacher_pad_size = pad_dataproto_to_divisor(teacher_batch, teacher_batch_divisor)
        metrics["opsd/teacher_forward_pad_size"] = float(teacher_pad_size)
        metrics["opsd/teacher_forward_divisor"] = float(teacher_batch_divisor)
        teacher_output = ref_worker_group.compute_ref_log_prob(teacher_batch)
        teacher_output = unpad_dataproto(teacher_output, pad_size=teacher_pad_size)
        teacher_log_prob[wrong_indices.to(device=teacher_log_prob.device)] = teacher_output.batch["ref_log_prob"].to(
            device=teacher_log_prob.device,
            dtype=torch.float32,
        )
        return {"teacher_log_prob": teacher_log_prob}, metrics

    @staticmethod
    def _get_ref_logprob_dp_size(ref_worker_group) -> int:
        mesh_name = "actor"
        try:
            dispatch_info = getattr(ref_worker_group, "_dispatch_info", {}).get(mesh_name)
            if dispatch_info is None:
                dispatch_info = ref_worker_group._query_dispatch_info(mesh_name)
                ref_worker_group._dispatch_info[mesh_name] = dispatch_info
            return max(int(rank) for rank in dispatch_info) + 1
        except Exception:
            return max(int(getattr(ref_worker_group, "world_size", 1)), 1)

    @staticmethod
    def _group_indices_by_uid(uids: np.ndarray) -> list[np.ndarray]:
        grouped_indices: dict[object, list[int]] = {}
        for idx, uid in enumerate(uids.tolist()):
            grouped_indices.setdefault(uid, []).append(idx)
        return [np.asarray(indices, dtype=np.int64) for indices in grouped_indices.values()]

    @staticmethod
    def _concat_dataprotos(data: list[DataProto]) -> DataProto | None:
        if not data:
            return None
        if len(data) == 1:
            return data[0]
        return DataProto.concat(data)

    def _filter_zero_variance_questions(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
    ) -> tuple[DataProto | None, dict[str, float]]:
        zero_var_filter_config = self.config.opsd.get("zero_var_filter", OmegaConf.create({}))
        if not bool(zero_var_filter_config.get("enable", False)):
            return batch, {"opsd/zero_var_filter_enabled": 0.0}

        eps = float(zero_var_filter_config.get("eps", 1e-8))
        target_group_count = int(self.config.data.train_batch_size)
        uid_groups = self._group_indices_by_uid(batch.non_tensor_batch["uid"])
        kept_group_indices = []
        group_reward_vars = []

        for group_indices in uid_groups:
            group_rewards = reward_tensor[group_indices].sum(-1).to(dtype=torch.float32)
            group_var = torch.var(group_rewards, unbiased=False).detach().item() if group_rewards.numel() > 0 else 0.0
            group_reward_vars.append(group_var)
            if group_var > eps:
                kept_group_indices.append(group_indices)

        metrics = {
            "opsd/zero_var_filter_enabled": 1.0,
            "opsd/zero_var_filter_eps": eps,
            "opsd/zero_var_questions_before": float(len(uid_groups)),
            "opsd/zero_var_questions_kept": float(len(kept_group_indices)),
            "opsd/zero_var_questions_dropped": float(len(uid_groups) - len(kept_group_indices)),
            "opsd/zero_var_refill_target_questions": float(target_group_count),
            "opsd/zero_var_reward_var_mean": float(np.mean(group_reward_vars)) if group_reward_vars else 0.0,
            "opsd/zero_var_reward_var_min": float(np.min(group_reward_vars)) if group_reward_vars else 0.0,
            "opsd/zero_var_reward_var_max": float(np.max(group_reward_vars)) if group_reward_vars else 0.0,
        }

        if not kept_group_indices:
            metrics["opsd/zero_var_refill_added_questions"] = 0.0
            metrics["opsd/zero_var_questions_after_refill"] = 0.0
            return None, metrics

        filtered_groups = [batch.select_idxs(group_indices) for group_indices in kept_group_indices]
        refill_added = 0
        if len(kept_group_indices) < target_group_count:
            refill_needed = target_group_count - len(kept_group_indices)
            for refill_idx in range(refill_needed):
                source_indices = kept_group_indices[refill_idx % len(kept_group_indices)]
                duplicated_group = batch.select_idxs(source_indices)
                duplicated_uid = str(uuid.uuid4())
                duplicated_group.non_tensor_batch["uid"] = np.array(
                    [duplicated_uid for _ in range(len(duplicated_group))],
                    dtype=object,
                )
                filtered_groups.append(duplicated_group)
            refill_added = refill_needed

        filtered_batch = self._concat_dataprotos(filtered_groups)
        metrics["opsd/zero_var_refill_added_questions"] = float(refill_added)
        metrics["opsd/zero_var_questions_after_refill"] = float(len(filtered_groups))
        metrics["opsd/zero_var_rows_after_refill"] = float(len(filtered_batch)) if filtered_batch is not None else 0.0
        return filtered_batch, metrics

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["temperature"] = rollout_config.temperature
        return self.actor_rollout_wg.update_actor(batch)

    def _compute_v2_advantages(self, batch: DataProto) -> dict[str, float]:
        batch = compute_advantage(
            batch,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.norm_adv_by_std_in_grpo,
            config=self.config.algorithm,
        )
        outcome_advantages = batch.batch["advantages"].to(dtype=torch.float32)
        device = outcome_advantages.device
        final_advantages = torch.zeros_like(outcome_advantages)
        response_mask = batch.batch["response_mask"].to(device=device).bool()
        step_ids = batch.batch["opsd_step_ids"].to(device=device)
        assistant_mask = response_mask & (step_ids >= 0)
        correct_mask = batch.batch["opsd_correct_mask"].to(device=device).bool()
        wrong_mask = (~correct_mask) & assistant_mask.any(dim=-1)
        old_log_probs = batch.batch["old_log_probs"].to(device=device, dtype=torch.float32)
        teacher_log_prob = batch.batch["teacher_log_prob"].to(device=device, dtype=torch.float32)

        final_advantages[correct_mask] = outcome_advantages[correct_mask] * assistant_mask[correct_mask].float()

        step_beta = float(self.config.opsd.get("step_beta", 1.0))
        step_clip_eps = float(self.config.opsd.get("step_clip_eps", 0.2))
        step_clip_lower = float(self.config.opsd.get("step_clip_lower", 1.0 - step_clip_eps))
        step_clip_upper = float(self.config.opsd.get("step_clip_upper", 1.0 + step_clip_eps))
        all_step_supports = []
        all_step_weights = []
        for row_idx in torch.nonzero(wrong_mask, as_tuple=False).flatten().tolist():
            row_adv_tokens = outcome_advantages[row_idx][assistant_mask[row_idx]]
            adv_sign = float(row_adv_tokens.mean().sign().item()) if row_adv_tokens.numel() > 0 else -1.0
            if adv_sign == 0.0:
                adv_sign = -1.0
            row_weights, row_step_supports, row_step_weights = _compute_error_step_weights_row(
                teacher_log_prob=teacher_log_prob[row_idx],
                old_log_probs=old_log_probs[row_idx],
                assistant_mask=assistant_mask[row_idx],
                step_ids=step_ids[row_idx],
                beta=step_beta,
                clip_lower=step_clip_lower,
                clip_upper=step_clip_upper,
                adv_sign=adv_sign,
            )
            final_advantages[row_idx] = (
                outcome_advantages[row_idx] * row_weights.to(device=final_advantages.device, dtype=final_advantages.dtype)
            )
            if row_step_supports.numel() > 0:
                all_step_supports.append(
                    row_step_supports.detach().to(device=final_advantages.device, dtype=torch.float32)
                )
            if row_step_weights.numel() > 0:
                all_step_weights.append(
                    row_step_weights.detach().to(device=final_advantages.device, dtype=torch.float32)
                )

        final_advantages = final_advantages * assistant_mask.float()
        batch.batch["advantages"] = final_advantages
        batch.batch["returns"] = final_advantages

        valid_mask = assistant_mask & (final_advantages != 0)
        step_supports = torch.cat(all_step_supports) if all_step_supports else torch.empty(0, dtype=torch.float32)
        step_weights = torch.cat(all_step_weights) if all_step_weights else torch.empty(0, dtype=torch.float32)
        return {
            "opsd/step_beta": step_beta,
            "opsd/step_clip_eps": step_clip_eps,
            "opsd/wrong_traj_count": wrong_mask.float().sum().detach().item(),
            "opsd/process_step_support_mean": step_supports.mean().detach().item() if step_supports.numel() else 0.0,
            "opsd/process_step_support_min": step_supports.min().detach().item() if step_supports.numel() else 0.0,
            "opsd/process_step_support_max": step_supports.max().detach().item() if step_supports.numel() else 0.0,
            "opsd/process_step_weight_mean": step_weights.mean().detach().item() if step_weights.numel() else 1.0,
            "opsd/process_step_weight_min": step_weights.min().detach().item() if step_weights.numel() else 1.0,
            "opsd/process_step_weight_max": step_weights.max().detach().item() if step_weights.numel() else 1.0,
            "opsd/final_adv_mean": final_advantages[valid_mask].mean().detach().item() if valid_mask.any() else 0.0,
            "opsd/final_adv_std": final_advantages[valid_mask].std().detach().item()
            if valid_mask.sum() > 1
            else 0.0,
        }

    def _compute_raw_reward_metrics(self, batch: DataProto, reward_tensor: torch.Tensor) -> dict:
        response_length = batch.batch["responses"].shape[-1]
        response_attention_mask = batch.batch["attention_mask"][:, -response_length:]
        response_length = response_attention_mask.sum(-1).float()
        non_aborted_mask = response_length > 0
        if not non_aborted_mask.any():
            return {}

        raw_sequence_reward = reward_tensor.sum(-1).to(dtype=torch.float32)
        raw_sequence_reward = raw_sequence_reward[non_aborted_mask]
        return {
            "critic/raw_reward/mean": torch.mean(raw_sequence_reward).detach().item(),
            "critic/raw_reward/max": torch.max(raw_sequence_reward).detach().item(),
            "critic/raw_reward/min": torch.min(raw_sequence_reward).detach().item(),
        }

    def _compute_opsd_data_metrics(self, batch: DataProto) -> dict:
        response_length = batch.batch["responses"].shape[-1]
        prompt_mask = batch.batch["attention_mask"][:, :-response_length]
        response_attention_mask = batch.batch["attention_mask"][:, -response_length:]

        prompt_length = prompt_mask.sum(-1).float()
        response_length = response_attention_mask.sum(-1).float()
        max_prompt_length = prompt_mask.size(-1)
        max_response_length = response_attention_mask.size(-1)

        aborted_mask = response_length == 0
        non_aborted_mask = ~aborted_mask
        if not non_aborted_mask.any():
            return {}

        sequence_score = batch.batch["token_level_scores"].sum(-1)
        reward_tensor = batch.batch.get("token_level_rewards", batch.batch["token_level_scores"])
        sequence_reward = reward_tensor.sum(-1)
        non_aborted_sequence_score = sequence_score[non_aborted_mask]
        non_aborted_sequence_reward = sequence_reward[non_aborted_mask]
        non_aborted_response_length = response_length[non_aborted_mask]

        metrics = {
            "critic/score/mean": torch.mean(non_aborted_sequence_score).detach().item(),
            "critic/score/max": torch.max(non_aborted_sequence_score).detach().item(),
            "critic/score/min": torch.min(non_aborted_sequence_score).detach().item(),
            "critic/rewards/mean": torch.mean(non_aborted_sequence_reward).detach().item(),
            "critic/rewards/max": torch.max(non_aborted_sequence_reward).detach().item(),
            "critic/rewards/min": torch.min(non_aborted_sequence_reward).detach().item(),
            "response_length/mean": torch.mean(response_length).detach().item(),
            "response_length/max": torch.max(response_length).detach().item(),
            "response_length/min": torch.min(response_length).detach().item(),
            "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
            .detach()
            .item(),
            "response_length_non_aborted/mean": torch.mean(non_aborted_response_length).detach().item(),
            "response_length_non_aborted/max": torch.max(non_aborted_response_length).detach().item(),
            "response_length_non_aborted/min": torch.min(non_aborted_response_length).detach().item(),
            "response_length_non_aborted/clip_ratio": torch.mean(
                torch.eq(non_aborted_response_length, max_response_length).float()
            )
            .detach()
            .item(),
            "response/aborted_ratio": torch.mean(aborted_mask.float()).detach().item(),
            "prompt_length/mean": torch.mean(prompt_length).detach().item(),
            "prompt_length/max": torch.max(prompt_length).detach().item(),
            "prompt_length/min": torch.min(prompt_length).detach().item(),
            "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float())
            .detach()
            .item(),
        }

        if "__num_turns__" in batch.non_tensor_batch:
            num_turns = batch.non_tensor_batch["__num_turns__"]
            metrics["num_turns/min"] = num_turns.min()
            metrics["num_turns/max"] = num_turns.max()
            metrics["num_turns/mean"] = num_turns.mean()

        if "tool_call_counts" in batch.non_tensor_batch:
            tool_call_counts = batch.non_tensor_batch["tool_call_counts"]
            metrics["tool_call_counts/min"] = tool_call_counts.min()
            metrics["tool_call_counts/max"] = tool_call_counts.max()
            metrics["tool_call_counts/mean"] = tool_call_counts.mean()

        return metrics

    def fit_agent(self):
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        checkpoint_manager = getattr(self, "checkpoint_manager", None)
        # workspace/opsd++v2 targets the verl==0.6.1 agent-loop flow, where _load_checkpoint()
        # restores actor/ref state through actor_rollout_wg.load_checkpoint() and async
        # rollout replicas will sync weights on demand via AgentLoopManager.wake_up().
        # Newer trainer variants expose checkpoint_manager.update_weights(...); keep the
        # call only when that path is actually available.
        if checkpoint_manager is not None and hasattr(checkpoint_manager, "update_weights"):
            checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        import time

        start_time = time.time()
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate_agent()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        print(f"Time taken to validate agent: {time.time() - start_time}")
        self.global_steps += 1

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            pprint(f"epoch {epoch}, step {self.global_steps} started")
            for batch_dict in self.train_dataloader:
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                metrics = {}
                timing_raw = {}

                batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])

                with marked_timer("step", timing_raw):
                    self.init_envs_and_agents(batch)
                    final_gen_batch_output, generate_metrics = self.generate_agent_trajectory(
                        timing_raw=timing_raw,
                        meta_info=batch.meta_info,
                    )
                    batch = batch.union(final_gen_batch_output)
                    metrics.update(generate_metrics)

                    with marked_timer("adv", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if "token_level_scores" not in batch.batch:
                            reward_tensor = self.reward_fn(batch)
                            batch.batch["token_level_scores"] = reward_tensor
                        else:
                            reward_tensor = batch.batch["token_level_scores"]

                        uids = batch.non_tensor_batch["uid"]
                        unique_uids = np.unique(uids)
                        valid_mask = torch.ones(len(uids), dtype=torch.bool)
                        solve_none = 0
                        solve_all = 0
                        correct_reward_threshold = float(self.config.opsd.get("correct_reward_threshold", 1.0))
                        for uid in unique_uids:
                            uid_mask = uids == uid
                            uid_rewards = reward_tensor[uid_mask].sum(-1)
                            if (uid_rewards < correct_reward_threshold).all():
                                valid_mask[uid_mask] = False
                                solve_none += 1
                            elif (uid_rewards >= correct_reward_threshold).all():
                                valid_mask[uid_mask] = False
                                solve_all += 1

                        metrics["batch/solve_none"] = solve_none
                        metrics["batch/solve_all"] = solve_all
                        metrics["batch/solve_partial"] = len(unique_uids) - solve_none - solve_all
                        metrics["opsd/correct_reward_threshold"] = correct_reward_threshold

                        metrics.update(self._compute_raw_reward_metrics(batch, reward_tensor))

                        if self.config.rllm.rejection_sample.enable:
                            if not valid_mask.any():
                                continue
                            batch = batch[valid_mask]
                            reward_tensor = batch.batch["token_level_scores"]

                        batch, zero_var_metrics = self._filter_zero_variance_questions(batch, reward_tensor)
                        metrics.update(zero_var_metrics)
                        if batch is None or len(batch) == 0:
                            continue

                        reward_tensor = batch.batch["token_level_scores"]
                        batch.batch["token_level_rewards"] = reward_tensor
                        sequence_scores = reward_tensor.sum(-1).to(dtype=torch.float32)
                        batch.batch["opsd_correct_mask"] = sequence_scores >= correct_reward_threshold

                        with marked_timer("old_log_prob", timing_raw):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=batch.batch["response_mask"],
                                loss_agg_mode=self.config.actor_rollout_ref.actor.loss_agg_mode,
                            )
                            metrics["actor/entropy"] = entropy_agg.detach().item()
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)

                    with marked_timer("ref", timing_raw):
                        teacher_outputs, teacher_metrics = self._compute_teacher_outputs(batch)
                        for key, value in teacher_outputs.items():
                            batch.batch[key] = value
                        metrics.update(teacher_metrics)

                    with marked_timer("advantage", timing_raw):
                        metrics.update(self._compute_v2_advantages(batch))

                    if self.config.rllm.mask_truncated_samples:
                        not_truncated_mask = batch.batch["attention_mask"][:, -1] == 0
                        batch = batch[not_truncated_mask]

                    if len(batch) == 0:
                        continue

                    metrics_batch = batch
                    batch = self._pad_dataproto_to_world_size(batch=batch)
                    self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("update_actor", timing_raw):
                        actor_output = self._update_actor(batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                    teacher_reinit_interval = int(self.config.opsd.get("teacher_reinit_interval", 0))
                    if teacher_reinit_interval > 0 and self.global_steps % teacher_reinit_interval == 0:
                        self.actor_rollout_wg.reinit_teacher_from_actor()
                        metrics["opsd/teacher_reinitialized"] = 1.0
                    else:
                        metrics["opsd/teacher_reinitialized"] = 0.0
                    metrics["opsd/teacher_reinit_interval"] = float(teacher_reinit_interval)

                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and self.global_steps % self.config.trainer.test_freq == 0:
                        with marked_timer("testing", timing_raw):
                            val_metrics = self._validate_agent()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and self.global_steps % self.config.trainer.save_freq == 0:
                        with marked_timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update(self._compute_opsd_data_metrics(metrics_batch))
                metrics.update(compute_timing_metrics(batch=metrics_batch, timing_raw=timing_raw))
                logger.log(data=metrics, step=self.global_steps)

                self.global_steps += 1

                if self.global_steps >= self.total_training_steps:
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate_agent()
                        pprint(f"Final validation metrics: {val_metrics}")
                        logger.log(data=val_metrics, step=self.global_steps)
                    return

    def _validate_agent(self):
        rewards_lst = []
        data_source_lst = []
        uid_lst = []
        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            test_batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object)
            n_val_samples = self.config.actor_rollout_ref.rollout.val_kwargs.n
            test_batch = test_batch.repeat(repeat_times=n_val_samples, interleave=True)
            test_batch.pop(["input_ids", "attention_mask", "position_ids"])  # these are not needed for environment based interaction
            test_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": False,
                "validate": True,
            }
            self.init_envs_and_agents(test_batch)

            if self.config.rllm.stepwise_advantage.enable:
                test_output_gen_batch = self.generate_agent_steps(meta_info=test_batch.meta_info, uids=test_batch.non_tensor_batch["uid"])
                # for validation, we only need the last step
                is_last_step = test_output_gen_batch.non_tensor_batch["is_last_step"]
                last_step_indices = np.where(is_last_step == True)[0]
                test_output_gen_batch = test_output_gen_batch.select_idxs(last_step_indices)  # This batch only has last steps
            else:
                test_output_gen_batch, _ = self.generate_agent_trajectory(meta_info=test_batch.meta_info)

            test_batch = test_batch.union(test_output_gen_batch)

            reward_tensor = test_batch.batch["token_level_scores"]

            rewards_lst.append(reward_tensor.sum(-1).cpu())
            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))
            uid_lst.append(test_batch.non_tensor_batch["uid"])

        reward_tensor = torch.cat(rewards_lst, dim=0)  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        # evaluate test_score based on data source
        data_source_reward = {}

        # to group for pass@k
        uid_tensor = np.concatenate(uid_lst, axis=0)
        data_source_uid_pass_rates = {}  # data source to {uid: pass or not}

        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]

            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

            # pass@k
            if data_source not in data_source_uid_pass_rates:
                data_source_uid_pass_rates[data_source] = {}

            uid = uid_tensor[i]
            if uid not in data_source_uid_pass_rates[data_source]:
                data_source_uid_pass_rates[data_source][uid] = 0  # default to not pass
            # take highest score
            data_source_uid_pass_rates[data_source][uid] = max(data_source_uid_pass_rates[data_source][uid], reward_tensor[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            # clip rewards to be between 0 and 1
            rewards_array = np.array(rewards)
            rewards_array = np.clip(rewards_array, 0, 1)
            metric_dict[f"val/test_score/{data_source}"] = np.mean(rewards_array)

        for data_source, pass_rates in data_source_uid_pass_rates.items():
            pass_k_lst = []
            for uid, pass_score in pass_rates.items():
                pass_k_lst.append(pass_score >= 1)  # assuming 1 means passed
            metric_dict[f"val/test_score/pass@k/{data_source}"] = np.mean(pass_k_lst)

        return metric_dict

    def generate_agent_trajectory(self, timing_raw=None, meta_info=None):
        """
        Generates agent trajectories by interacting with the environment. Does not close or reset the environment afterwards

        Args:
            envs: The environments in which the agent interacts.
            agents: The agents to use for interation.
            timing_raw: Dictionary to store timing information for profiling.
            meta_info (optional): Metadata for veRL generation.

        Returns:
            DataProto: Representation of the agent's trajectories.
            Dict[str:float]: Metrics for the generation process.
        """
        if timing_raw is None:
            timing_raw = {}
        with marked_timer("collect_trajectory", timing_raw):
            trajectories = []
            if self.async_rollout_mode:
                gen_seq_generator = self.generate_agent_trajectories_async(timing_raw=timing_raw, meta_info=meta_info, mode="Token")
                for _, trajectory in enumerate(gen_seq_generator):
                    trajectories.append(trajectory)
            else:
                raise ValueError("Only async rollout mode is supported")
        # Sort trajectories by their idx, to ensure they are in order.
        trajectories.sort(key=lambda x: x["idx"])

        with marked_timer("transform_trajectory", timing_raw):
            # Transform the raw trajectories into DataProto format.
            final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)
        return final_gen_batch_output, metrics

    def generate_agent_steps(self, timing_raw=None, meta_info=None, uids=None):
        """
        Generates agent trajectories by interacting with the environment. Does not close or reset the environment afterwards.

        Returns:
            DataProto: Representation of the last step of agent's trajectories.
            Dict[str:List[DataProto]]: Index of the trajectory to the rest of the steps from the trajectory.
        """
        if timing_raw is None:
            timing_raw = {}
        if uids is None:
            uids = []
        with marked_timer("collect_trajectory", timing_raw):
            steps = []
            gen_seq_generator = self.generate_agent_trajectories_async(timing_raw=timing_raw, meta_info=meta_info, mode="Step")
            for _, trajectory in enumerate(gen_seq_generator):
                steps.append(trajectory)
        # Sort trajectories by their idx, to ensure they are in order.
        steps.sort(key=lambda x: x["idx"])

        with marked_timer("transform_trajectory", timing_raw):
            # Transform the raw trajectories into DataProto format.
            final_gen_batch_output = self._transform_agent_steps(steps, uids=uids)
        return final_gen_batch_output

    def _transform_agent_trajectories(self, trajectories: list[dict]):
        """
        Helper function to transform a list of trajectories into tokenized DataProto format.

        Args:
            trajectories (list of dict): List of trajectories to process.

        Returns:
            DataProto: A structured dataset containing input tokens, masks, and rewards.
        """
        from verl.utils.torch_functional import pad_sequence_to_length

        all_initial_tokens_list = []
        all_response_tokens_list = []
        all_masks_list = []
        all_step_ids_list = []
        traj_scores = []
        chat_completions = []
        traj_metrics = []
        termination_reasons = []
        traj_masked_out = []
        traj_max_steps = []
        traj_max_response_lengths = []
        traj_max_prompt_lengths = []
        rollout_answers = []
        tool_feedbacks_list = []
        last_assistant_contents = []
        metrics = {}

        for traj in trajectories:
            prompt_tokens = traj["prompt_tokens"]
            response_tokens = traj["response_tokens"]
            # test if trajectory is empty
            assert prompt_tokens.numel() != 0 and response_tokens.numel() != 0, f"Both prompt {prompt_tokens.numel()} and response {response_tokens.numel()} of trajectory shouldn't be empty. Please check make sure environment is working and the config"
            all_initial_tokens_list.append(prompt_tokens)
            all_response_tokens_list.append(response_tokens)
            all_masks_list.append(traj["response_masks"])
            all_step_ids_list.append(traj["response_step_ids"])
            traj_scores.append(traj["trajectory_reward"])
            chat_completions.append(traj["chat_completions"])
            traj_metrics.append(traj["metrics"])
            termination_reasons.append(traj.get("termination_reason"))
            traj_masked_out.append(bool(traj.get("masked_out", False)))
            traj_max_steps.append(int(traj.get("max_steps", self.config.rllm.agent.max_steps)))
            traj_max_response_lengths.append(int(traj.get("max_response_length", self.config.data.max_response_length)))
            traj_max_prompt_lengths.append(int(traj.get("max_prompt_length", self.config.data.max_prompt_length)))
            rollout_answers.append(str(traj.get("rollout_answer", "") or ""))
            tool_feedbacks_list.append(list(traj.get("tool_feedbacks", []) or []))
            last_assistant_contents.append(str(traj.get("last_assistant_content", "") or ""))

        # Flatten traj_metrics into a dict of lists
        traj_metrics = {k: [d[k] for d in traj_metrics] for k in traj_metrics[0]}
        # Aggregate metrics (mean, min, max)
        for k, v_list in traj_metrics.items():
            v_list = [v for v in v_list if v is not None and v >= 0]
            if not v_list:
                continue
            v_list = np.array(v_list)
            metrics.update(
                {
                    f"traj/{k}_mean": v_list.mean(),
                    f"traj/{k}_min": v_list.min(),
                    f"traj/{k}_max": v_list.max(),
                }
            )

        # Save chat completions to a file
        save_dir = os.path.join(self.config.trainer.default_local_dir, "chat_completions")
        os.makedirs(save_dir, exist_ok=True)
        # Save it into a jsonl files (self.global_steps)
        with open(os.path.join(save_dir, f"{self.global_steps}.jsonl"), "w") as f:
            for chat_completion in chat_completions:
                f.write(json.dumps(chat_completion) + "\n")

        # left pad prompts
        max_prompt_length = self.config.data.max_prompt_length
        prompts_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(i, dims=[0]) for i in all_initial_tokens_list],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(dims=[1])
        prompts_batch = pad_sequence_to_length(prompts_batch, max_prompt_length, self.tokenizer.pad_token_id, left_pad=True)
        prompts_batch = prompts_batch[:, -max_prompt_length:]

        # right pad responses
        max_response_length = self.config.data.max_response_length
        response_batch = torch.nn.utils.rnn.pad_sequence(
            all_response_tokens_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        response_batch = pad_sequence_to_length(response_batch, max_response_length, self.tokenizer.pad_token_id, left_pad=False)
        response_batch = response_batch[:, :max_response_length]

        # input_ids
        trajectory_batch = torch.concat([prompts_batch, response_batch], dim=1)

        # attention mask
        prompt_lengths = torch.as_tensor([len(t) for t in all_initial_tokens_list]).clamp_(min=0, max=max_prompt_length)
        prompt_pos = torch.arange(max_prompt_length).unsqueeze(0)
        prompt_mask = prompt_pos >= (max_prompt_length - prompt_lengths.unsqueeze(1))

        response_lengths = torch.as_tensor([len(t) for t in all_response_tokens_list]).clamp_(min=0, max=max_response_length)
        resp_pos = torch.arange(max_response_length).unsqueeze(0)
        response_mask = resp_pos < response_lengths.unsqueeze(1)

        attention_mask = torch.cat([prompt_mask, response_mask], dim=1).long()

        # loss mask
        traj_mask = torch.nn.utils.rnn.pad_sequence(all_masks_list, batch_first=True, padding_value=0)
        traj_mask = pad_sequence_to_length(traj_mask, max_response_length, 0, left_pad=False)
        traj_mask = traj_mask[:, :max_response_length]

        opsd_step_ids = torch.nn.utils.rnn.pad_sequence(all_step_ids_list, batch_first=True, padding_value=-1)
        opsd_step_ids = pad_sequence_to_length(opsd_step_ids, max_response_length, -1, left_pad=False)
        opsd_step_ids = opsd_step_ids[:, :max_response_length].long()

        # position_ids
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

        # Place all rewards to last response token (e.g., eos token)
        score_batch = torch.zeros_like(response_batch, dtype=torch.float32)

        for i, score in enumerate(traj_scores):
            resp_len = response_lengths[i]
            if resp_len > 0 and resp_len <= score_batch.shape[1]:
                score_batch[i, resp_len - 1] = score

        tensor_batch = {
            "input_ids": trajectory_batch,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": response_batch,
            "prompts": prompts_batch,
            "token_level_scores": score_batch,
            "response_mask": traj_mask,
            "opsd_step_ids": opsd_step_ids,
        }

        non_tensor_batch = {
            "termination_reasons": np.array(termination_reasons, dtype=object),
            "traj_masked_out": np.array(traj_masked_out),
            "traj_max_steps": np.array(traj_max_steps),
            "traj_max_response_lengths": np.array(traj_max_response_lengths),
            "traj_max_prompt_lengths": np.array(traj_max_prompt_lengths),
            "rollout_answers": np.array(rollout_answers, dtype=object),
            "tool_feedbacks": np.array(tool_feedbacks_list, dtype=object),
            "last_assistant_contents": np.array(last_assistant_contents, dtype=object),
        }

        result = DataProto.from_dict(tensors=tensor_batch, non_tensors=non_tensor_batch)
        self.visualize_trajectory(result)

        return result, metrics

    def visualize_trajectory(self, tensor_batch, sample_idx=0, max_samples=1, mask_key="response_mask"):
        """
        Visualize the trajectory from tensor_batch using the shared visualization utility.
        """
        from rllm.utils.visualization import visualize_trajectories

        if len(tensor_batch) == 0:
            return

        end_idx = min(sample_idx + max_samples, len(tensor_batch))
        indices = list(range(sample_idx, end_idx))

        visualize_trajectories(
            batch=tensor_batch,
            tokenizer=self.tokenizer,
            sample_indices=indices,
            mask_key=mask_key,
            reward_key="token_level_scores",
            show_workflow_metadata=False,
        )

    def generate_agent_trajectories_async(self, timing_raw=None, meta_info=None, mode="Token"):
        """
        Generates agent trajectories asynchronously using the agent execution engine.

        This method runs the asynchronous `trajectory_generator` in a
        separate thread and yields the results synchronously through a queue.
        This allows the main training loop (which might be synchronous) to consume
        asynchronously generated trajectories.

        Args:
            timing_raw (dict, optional): Dictionary to store timing information. Defaults to {}.
            meta_info (dict, optional): Additional metadata for the generation process. Defaults to None.

        Yields:
            Any: Items generated by the `trajectory_generator`, typically
                 representing parts or results of agent trajectories in token format.
        """
        if timing_raw is None:
            timing_raw = {}
        queue = Queue()

        def runner():
            async def consume():
                async for item in self.agent_execution_engine.trajectory_generator(timing_raw=timing_raw, mode=mode, meta_info=meta_info):
                    queue.put(item)
                queue.put(None)  # sentinel to signal done

            asyncio.run(consume())

        Thread(target=runner, daemon=True).start()
        while True:
            item = queue.get()
            if item is None:
                break
            yield item

    def _transform_agent_steps(self, steps: list[dict], uids: np.ndarray):
        from verl.utils.torch_functional import pad_sequence_to_length

        overlong_filter = self.config.rllm.agent.get("overlong_filter", False)
        overlong_reasons = {"TRUNCATION", "MAX_STEPS", "TIMEOUT"}

        all_prompts_list = []
        all_responses_list = []

        step_numbers = []  # number of steps of each episode, 0 indexed
        all_steps_idx_list = []
        all_steps_is_last_step_list = []
        all_steps_step_num = []  # total number of steps the trajectory this step belongs to have
        all_steps_step_ids = []
        all_steps_masked_out = []  # whether this step should be masked out due to overlong filter
        training_rewards = []
        all_mc_returns = []  # Monte Carlo returns for each episode
        # the last step will have reward assigned and be used for advantage calculation

        for episode in steps:
            episode_steps = episode["steps"]
            idx = episode["idx"]
            training_reward = episode["trajectory_reward"]
            mc_returns = episode["mc_returns"]
            termination_reason = episode.get("termination_reason")

            # Mask out overlong trajectories
            masked_out = overlong_filter and termination_reason in overlong_reasons

            all_prompts_list.extend([torch.tensor(self.tokenizer.encode(s["prompt"], add_special_tokens=False), dtype=torch.long) for s in episode_steps])
            all_responses_list.extend([torch.tensor(self.tokenizer.encode(s["response"], add_special_tokens=False), dtype=torch.long) for s in episode_steps])

            step_numbers.append(len(episode_steps) - 1)
            training_rewards.append(training_reward)
            all_mc_returns.extend(mc_returns)

            all_steps_idx_list.extend([idx for _ in range(len(episode_steps))])
            all_steps_is_last_step_list.extend([False for _ in range(len(episode_steps))])
            all_steps_is_last_step_list[-1] = True

            all_steps_step_num.extend([len(episode_steps) for _ in range(len(episode_steps))])
            all_steps_step_ids.extend([f"{uids[idx]}_step{i}" for i in range(len(episode_steps))])
            all_steps_masked_out.extend([masked_out for _ in range(len(episode_steps))])

        # left pad prompts
        max_prompt_length = self.config.data.max_prompt_length
        prompts_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(i, dims=[0]) for i in all_prompts_list],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(dims=[1])
        prompts_batch = pad_sequence_to_length(prompts_batch, max_prompt_length, self.tokenizer.pad_token_id, left_pad=True)
        prompts_batch = prompts_batch[:, -max_prompt_length:]

        # right pad responses
        max_response_length = self.config.data.max_response_length
        response_batch = torch.nn.utils.rnn.pad_sequence(
            all_responses_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        response_batch = pad_sequence_to_length(response_batch, max_response_length, self.tokenizer.pad_token_id, left_pad=False)
        response_batch = response_batch[:, :max_response_length]

        # input_ids
        complete_step_batch = torch.concat([prompts_batch, response_batch], dim=1)

        # attention mask
        prompt_lengths = torch.as_tensor([len(t) for t in all_prompts_list]).clamp_(min=0, max=max_prompt_length)
        prompt_pos = torch.arange(max_prompt_length).unsqueeze(0)
        prompt_mask = prompt_pos >= (max_prompt_length - prompt_lengths.unsqueeze(1))

        response_lengths = torch.as_tensor([len(t) for t in all_responses_list]).clamp_(min=0, max=max_response_length)
        resp_pos = torch.arange(max_response_length).unsqueeze(0)
        response_mask = resp_pos < response_lengths.unsqueeze(1)

        attention_mask = torch.cat([prompt_mask, response_mask], dim=1).long()

        # loss mask
        traj_mask = attention_mask[:, max_prompt_length:]
        # apply overlong filter by zeroing out masked trajectories
        if overlong_filter:
            overlong_mask = torch.tensor(all_steps_masked_out, dtype=torch.bool).unsqueeze(1)
            traj_mask = traj_mask * (~overlong_mask).long()

        # position_ids
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

        # Place all rewards to last response token of each step
        score_batch = torch.zeros_like(response_batch, dtype=torch.float32)
        mc_return_batch = torch.zeros_like(response_batch, dtype=torch.float32)

        step_index = 0
        for i, traj_score in enumerate(training_rewards):
            step_num = step_numbers[i] + 1  # since step_numbers is 0 indexed
            for _ in range(step_num):
                resp_len = response_lengths[step_index]
                if resp_len > 0 and resp_len <= score_batch.shape[1]:
                    score_batch[step_index, resp_len - 1] = traj_score
                    mc_return_batch[step_index, resp_len - 1] = all_mc_returns[step_index]
                step_index += 1
        assert step_index == score_batch.shape[0], f"Number of total steps used should equal to batch size, but got {step_index} and {score_batch.shape[0]}"

        tensor_batch = {
            "input_ids": complete_step_batch,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": response_batch,
            "prompts": prompts_batch,
            "token_level_scores": score_batch,
            "mc_returns": mc_return_batch,
            "response_mask": traj_mask,
        }

        batch_id = str(uuid.uuid4())
        non_tensor_batch = {
            "idxs": np.array(all_steps_idx_list),
            "step_nums": np.array(all_steps_step_num),
            "is_last_step": np.array(all_steps_is_last_step_list),
            "is_pad_step": np.array([False for _ in range(len(all_steps_idx_list))]),
            "batch_id": np.array([batch_id for _ in range(len(all_steps_idx_list))]),  # in case need to differentiate which iteration the step is coming from
            "step_ids": np.array(all_steps_step_ids),
        }

        meta_info = {"repeat_counts": [x + 1 for x in step_numbers]}

        result = DataProto.from_dict(tensors=tensor_batch, non_tensors=non_tensor_batch, meta_info=meta_info)

        # Find indices of last steps for visualization
        last_step_indices = [i for i, is_last in enumerate(non_tensor_batch["is_last_step"]) if is_last]
        if last_step_indices:
            sample_indices = np.random.choice(last_step_indices, size=min(2, len(last_step_indices)), replace=False)
            for idx in sample_indices:
                self.visualize_trajectory(result, sample_idx=idx, max_samples=1)
        return result

    def _stepwise_advantage_broadcast(self, last_step_batch, other_step_batch):
        """
        Broadcast the advantage from last_step_batch to all other steps.
        """

        # NOTE: Currently takes the average of advantages. For GRPO, advantage and returns is uniform for each token so this makes no difference.
        # NOTE: For simplicity, assumes advantage and return is the same, which also holds for GRPO variants
        if "response_mask" not in other_step_batch.batch.keys():
            other_step_batch.batch["response_mask"] = compute_response_mask(other_step_batch)
        if "response_mask" not in last_step_batch.batch.keys():
            last_step_batch.batch["response_mask"] = compute_response_mask(last_step_batch)
        src_indices = last_step_batch.non_tensor_batch["idxs"]
        src_total_steps = last_step_batch.non_tensor_batch["step_nums"]
        tgt_indices = other_step_batch.non_tensor_batch["idxs"]
        src_advantages = last_step_batch.batch["advantages"]
        src_mask = last_step_batch.batch["response_mask"]
        tgt_mask = other_step_batch.batch["response_mask"]

        # Build idx -> scalar advantage
        idx_to_scalar_adv = {}
        for i, idx in enumerate(src_indices):
            mask = src_mask[i].bool()
            scalar = src_advantages[i][mask].mean()

            if self.config.rllm.stepwise_advantage.normalize_by_steps:
                # normalize the advantage against number of steps
                scalar = scalar / src_total_steps[i]
                # reassign the normalized advantage to last_step_batch as well
                last_step_batch.batch["advantages"][i][mask] = scalar

            idx_to_scalar_adv[int(idx)] = scalar

        # Create new tensor for other_step_batch with per-token assignment
        scalar_rows = torch.stack([torch.full_like(tgt_mask[i], fill_value=idx_to_scalar_adv[int(idx)], dtype=torch.float32) for i, idx in enumerate(tgt_indices)])  # shape: (N2, T)

        # Apply the response mask of the target batch
        final_advantage = scalar_rows * tgt_mask

        # Assignment
        other_step_batch.batch["advantages"] = final_advantage
        other_step_batch.batch["returns"] = final_advantage

    def _pad_dataproto_to_world_size(self, batch):
        world_sizes = []
        if self.use_critic and self.critic_wg.world_size != 0:
            world_sizes.append(self.critic_wg.world_size)
        if self.use_reference_policy and self.ref_policy_wg.world_size != 0:
            world_sizes.append(self.ref_policy_wg.world_size)
        if self.use_rm and self.rm_wg.world_size != 0:
            world_sizes.append(self.rm_wg.world_size)
        if self.hybrid_engine:
            if self.actor_rollout_wg.world_size != 0:
                world_sizes.append(self.actor_rollout_wg.world_size)
        else:
            if self.actor_wg.world_size != 0:
                world_sizes.append(self.actor_wg.world_size)
            if self.rollout_wg.world_size != 0:
                world_sizes.append(self.rollout_wg.world_size)
        if not world_sizes:
            return batch

        world_size = reduce(math.lcm, world_sizes)

        original_batch_size = batch.batch["prompts"].shape[0]
        batch, pad_size = pad_dataproto_to_divisor(batch, world_size)

        # for the padded dataproto, make the traj mask to 0. is_last_step also False
        for i in range(pad_size):
            idx = original_batch_size + i
            if "is_last_step" in batch.non_tensor_batch:
                batch.non_tensor_batch["is_last_step"][idx] = False
            if "is_pad_step" in batch.non_tensor_batch:
                batch.non_tensor_batch["is_pad_step"][idx] = True

        return batch

    def shutdown(self):
        if hasattr(self, "agent_execution_engine") and self.agent_execution_engine is not None:
            self.agent_execution_engine.shutdown()
            self.agent_execution_engine = None
