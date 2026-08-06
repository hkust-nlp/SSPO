import uuid
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics

from rllm.trainer.verl.agent_ppo_trainer import AgentPPOTrainer


class ZeroVarAgentPPOTrainer(AgentPPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        zero_var_filter_config = self.config.rllm.get("zero_var_filter", OmegaConf.create({}))
        if bool(zero_var_filter_config.get("enable", False)) and self.config.rllm.stepwise_advantage.enable:
            raise NotImplementedError("workspace/rl zero variance filtering currently supports trajectory-level advantage only")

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

    def _compute_raw_reward_metrics(self, batch: DataProto, reward_tensor: torch.Tensor) -> dict[str, float]:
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

    def _filter_zero_variance_questions(
        self,
        batch: DataProto,
        reward_tensor: torch.Tensor,
    ) -> tuple[DataProto | None, dict[str, float]]:
        zero_var_filter_config = self.config.rllm.get("zero_var_filter", OmegaConf.create({}))
        if not bool(zero_var_filter_config.get("enable", False)):
            return batch, {"batch/zero_var_filter_enabled": 0.0}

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
            "batch/zero_var_filter_enabled": 1.0,
            "batch/zero_var_filter_eps": eps,
            "batch/zero_var_groups_before": float(len(uid_groups)),
            "batch/zero_var_groups_kept": float(len(kept_group_indices)),
            "batch/zero_var_groups_dropped": float(len(uid_groups) - len(kept_group_indices)),
            "batch/zero_var_refill_target_groups": float(target_group_count),
            "batch/zero_var_reward_var_mean": float(np.mean(group_reward_vars)) if group_reward_vars else 0.0,
            "batch/zero_var_reward_var_min": float(np.min(group_reward_vars)) if group_reward_vars else 0.0,
            "batch/zero_var_reward_var_max": float(np.max(group_reward_vars)) if group_reward_vars else 0.0,
        }

        if not kept_group_indices:
            metrics["batch/zero_var_refill_added_groups"] = 0.0
            metrics["batch/zero_var_groups_after_refill"] = 0.0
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
        metrics["batch/zero_var_refill_added_groups"] = float(refill_added)
        metrics["batch/zero_var_groups_after_refill"] = float(len(filtered_groups))
        metrics["batch/zero_var_rows_after_refill"] = float(len(filtered_batch)) if filtered_batch is not None else 0.0
        return filtered_batch, metrics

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

        for epoch in range(self.config.trainer.total_epochs):
            pprint(f"epoch {epoch}, step {self.global_steps} started")
            for batch_dict in self.train_dataloader:
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                batch = batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n,
                    interleave=True,
                )

                metrics = {}
                timing_raw = {}

                batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])

                with marked_timer("step", timing_raw):
                    self.init_envs_and_agents(batch)

                    if self.config.rllm.stepwise_advantage.enable:
                        final_gen_batch_output = self.generate_agent_steps(
                            timing_raw=timing_raw,
                            meta_info=batch.meta_info,
                            uids=batch.non_tensor_batch["uid"],
                        )
                        repeat_counts = final_gen_batch_output.meta_info["repeat_counts"]
                        batch = batch.sample_level_repeat(repeat_counts)
                        final_gen_batch_output.meta_info.pop("repeat_counts", None)
                        batch = batch.union(final_gen_batch_output)
                        batch = self._pad_dataproto_to_world_size(batch=batch)
                    else:
                        final_gen_batch_output, generate_metrics = self.generate_agent_trajectory(
                            timing_raw=timing_raw,
                            meta_info=batch.meta_info,
                        )
                        batch = batch.union(final_gen_batch_output)
                        metrics.update(generate_metrics)

                    if self.use_critic:
                        with marked_timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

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
                        for uid in unique_uids:
                            uid_mask = uids == uid
                            uid_rewards = reward_tensor[uid_mask].sum(-1)

                            if (uid_rewards <= 0).all():
                                valid_mask[uid_mask] = False
                                solve_none += 1
                            elif (uid_rewards >= 1).all():
                                valid_mask[uid_mask] = False
                                solve_all += 1

                        metrics["batch/solve_none"] = solve_none
                        metrics["batch/solve_all"] = solve_all
                        metrics["batch/solve_partial"] = len(unique_uids) - solve_none - solve_all
                        metrics.update(self._compute_raw_reward_metrics(batch, reward_tensor))

                        if self.config.rllm.rejection_sample.enable:
                            token_level_rewards = None
                            if self.config.rllm.stepwise_advantage.enable:
                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                non_pad_steps = batch.select_idxs(non_pad_step_indices)
                                is_last_step = non_pad_steps.non_tensor_batch["is_last_step"]
                                valid_last_step_indices = np.where(is_last_step == True)[0]
                                last_step_batch = batch.select_idxs(valid_last_step_indices)
                                token_level_rewards = last_step_batch.batch["token_level_scores"]
                            else:
                                token_level_rewards = batch.batch["token_level_scores"]
                            full_sequence_score = token_level_rewards.sum(-1)
                            metrics["critic/full-score/mean"] = torch.mean(full_sequence_score).detach().item()
                            metrics["critic/full-score/max"] = torch.max(full_sequence_score).detach().item()
                            metrics["critic/full-score/min"] = torch.min(full_sequence_score).detach().item()

                            if not valid_mask.any():
                                continue

                            batch = batch[valid_mask]

                            if self.config.rllm.stepwise_advantage.enable and self.config.rllm.stepwise_advantage.mode == "broadcast":
                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                batch = batch.select_idxs(non_pad_step_indices)

                                is_last_step = batch.non_tensor_batch["is_last_step"]
                                valid_last_step_indices = np.where(is_last_step == True)[0]
                                not_last_step_indices = np.where(is_last_step == False)[0]
                                last_step_batch = batch.select_idxs(valid_last_step_indices)
                                non_last_step_batch = batch.select_idxs(not_last_step_indices)

                                num_trainer_replicas = self.actor_rollout_wg.world_size
                                max_batch_size = (
                                    last_step_batch.batch["input_ids"].shape[0] // num_trainer_replicas
                                ) * num_trainer_replicas
                                if not max_batch_size:
                                    continue

                                size_mask = torch.zeros(last_step_batch.batch["input_ids"].shape[0], dtype=torch.bool)
                                size_mask[:max_batch_size] = True
                                last_step_batch = last_step_batch[size_mask]

                                valid_last_step_idxs = last_step_batch.non_tensor_batch["idxs"]
                                non_last_step_idxs = non_last_step_batch.non_tensor_batch["idxs"]
                                non_last_step_mask = np.isin(non_last_step_idxs, valid_last_step_idxs)
                                non_last_step_batch = non_last_step_batch[non_last_step_mask]

                                batch = DataProto.concat([last_step_batch, non_last_step_batch])
                                batch = self._pad_dataproto_to_world_size(batch)
                            else:
                                num_trainer_replicas = self.actor_rollout_wg.world_size
                                max_batch_size = (batch.batch["input_ids"].shape[0] // num_trainer_replicas) * num_trainer_replicas
                                if not max_batch_size:
                                    continue

                                size_mask = torch.zeros(batch.batch["input_ids"].shape[0], dtype=torch.bool)
                                size_mask[:max_batch_size] = True
                                batch = batch[size_mask]
                                reward_tensor = batch.batch["token_level_scores"]

                        batch, zero_var_metrics = self._filter_zero_variance_questions(batch, reward_tensor)
                        metrics.update(zero_var_metrics)
                        if batch is None or len(batch) == 0:
                            continue

                        reward_tensor = batch.batch["token_level_scores"]

                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                            entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                            old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)

                            if "rollout_log_probs" in batch.batch.keys():
                                rollout_old_log_probs = batch.batch["rollout_log_probs"]
                                actor_old_log_probs = batch.batch["old_log_probs"]
                                attention_mask = batch.batch["attention_mask"]
                                responses = batch.batch["responses"]
                                response_length = responses.size(1)
                                response_mask = attention_mask[:, -response_length:]

                                rollout_probs = torch.exp(rollout_old_log_probs)
                                actor_probs = torch.exp(actor_old_log_probs)
                                rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                                rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                                rollout_probs_diff_max = torch.max(rollout_probs_diff)
                                rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                                rollout_probs_diff_std = torch.std(rollout_probs_diff)
                                metrics.update(
                                    {
                                        "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                        "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                        "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                    }
                                )

                        if self.use_reference_policy:
                            with marked_timer("ref", timing_raw):
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        if self.config.rllm.stepwise_advantage.enable:
                            if self.config.rllm.stepwise_advantage.mode == "per_step":
                                batch.batch["token_level_rewards"] = batch.batch["mc_returns"]
                                batch.non_tensor_batch["uid"] = batch.non_tensor_batch["step_ids"]

                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                batch = batch.select_idxs(non_pad_step_indices)
                            elif self.config.rllm.stepwise_advantage.mode == "broadcast":
                                is_last_step = batch.non_tensor_batch["is_last_step"]
                                last_step_indices = np.where(is_last_step == True)[0]
                                other_step_indices = np.where(is_last_step == False)[0]
                                other_step_batch = batch.select_idxs(other_step_indices)
                                batch = batch.select_idxs(last_step_indices)
                            else:
                                raise ValueError(f"Stepwise advantage mode {self.config.rllm.stepwise_advantage.mode} not supported")

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=self.config.algorithm.norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                        if self.config.rllm.stepwise_advantage.enable and self.config.rllm.stepwise_advantage.mode == "broadcast":
                            self._stepwise_advantage_broadcast(batch, other_step_batch=other_step_batch)
                            batch = DataProto.concat([batch, other_step_batch])

                    if self.config.rllm.mask_truncated_samples:
                        mask = batch.batch["attention_mask"][:, -1] == 1
                        batch = batch[~mask]

                    batch = self._pad_dataproto_to_world_size(batch=batch)
                    self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and self.global_steps % self.config.trainer.test_freq == 0:
                        with marked_timer("testing", timing_raw):
                            val_metrics: dict = self._validate_agent()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and self.global_steps % self.config.trainer.save_freq == 0:
                        with marked_timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                logger.log(data=metrics, step=self.global_steps)

                self.global_steps += 1

                if self.global_steps >= self.total_training_steps:
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate_agent()
                        pprint(f"Final validation metrics: {val_metrics}")
                        logger.log(data=val_metrics, step=self.global_steps)
                    return
