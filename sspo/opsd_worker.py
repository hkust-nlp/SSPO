import os
from copy import deepcopy
from types import MethodType
from typing import Any, Iterator

import torch
from omegaconf import DictConfig, OmegaConf

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch
from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker


def _teacher_ckpt_path(path: str | None) -> str | None:
    if path is None:
        return None
    return os.path.join(os.path.dirname(path), "teacher")


def _legacy_teacher_ckpt_path(path: str | None) -> str | None:
    if path is None:
        return None
    return os.path.join(os.path.dirname(path), "teacher_ema")


def _iter_named_state_tensors(module: Any, prefix: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    for name, tensor in module.named_parameters(recurse=True):
        yield prefix + name, tensor
    for name, tensor in module.named_buffers(recurse=True):
        yield prefix + name, tensor


def _move_like(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.device != target.device or source.dtype != target.dtype:
        return source.to(device=target.device, dtype=target.dtype)
    return source


def _extract_log_prob_and_entropy(forward_outputs, calculate_entropy: bool):
    if isinstance(forward_outputs, dict):
        log_prob = forward_outputs["log_probs"]
        entropy = forward_outputs.get("entropys") if calculate_entropy else None
        return log_prob, entropy

    if isinstance(forward_outputs, tuple):
        entropy, log_prob = forward_outputs
        if not calculate_entropy:
            entropy = None
        return log_prob, entropy

    raise TypeError(f"Unsupported _forward_micro_batch output type: {type(forward_outputs)}")


def _opsd_update_policy(self, data: DataProto):
    self.actor_module.train()

    temperature = data.meta_info["temperature"]
    pad_token_id = data.meta_info.get("pad_token_id", 0)
    use_prefix_grouper = getattr(self, "use_prefix_grouper", False)
    select_keys = [
        "responses",
        "response_mask",
        "input_ids",
        "attention_mask",
        "position_ids",
        "old_log_probs",
        "advantages",
    ]
    if self.config.use_kl_loss:
        select_keys.append("ref_log_prob")
    if use_prefix_grouper and "prompts" in data.batch.keys():
        select_keys.append("prompts")
    if "rollout_is_weights" in data.batch.keys():
        select_keys.append("rollout_is_weights")
    if "rollout_log_probs" in data.batch.keys():
        select_keys.append("rollout_log_probs")

    has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
    non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
    if use_prefix_grouper and "uid" in data.non_tensor_batch.keys():
        non_tensor_select_keys.append("uid")

    data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
    mini_batches = data.split(self.config.ppo_mini_batch_size)
    on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

    metrics = {}

    for _ in range(self.config.ppo_epochs):
        for mini_batch in mini_batches:
            if self.config.use_dynamic_bsz:
                max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
            else:
                self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

            self.actor_optimizer.zero_grad()

            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                micro_batch_metrics = {}
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                response_mask = model_inputs["response_mask"]
                old_log_prob = model_inputs["old_log_probs"]
                advantages = model_inputs["advantages"]
                entropy_coeff = self.config.entropy_coeff
                loss_agg_mode = self.config.loss_agg_mode
                calculate_entropy = entropy_coeff != 0
                if hasattr(self.config, "calculate_entropy"):
                    calculate_entropy = bool(self.config.get("calculate_entropy", False)) or calculate_entropy

                if self.config.use_dynamic_bsz:
                    loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                else:
                    loss_scale_factor = 1 / self.gradient_accumulation

                forward_outputs = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                )
                log_prob, entropy = _extract_log_prob_and_entropy(forward_outputs, calculate_entropy)

                if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                    old_log_prob = model_inputs["old_log_probs"]
                elif on_policy:
                    old_log_prob = log_prob.detach()

                loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                rollout_is_weights = model_inputs.get("rollout_is_weights", None)
                policy_loss_fn = get_policy_loss_fn(loss_mode)
                pg_loss, pg_metrics = policy_loss_fn(
                    old_log_prob=old_log_prob,
                    log_prob=log_prob,
                    advantages=advantages,
                    response_mask=response_mask,
                    loss_agg_mode=loss_agg_mode,
                    config=self.config,
                    rollout_is_weights=rollout_is_weights,
                )
                micro_batch_metrics.update(pg_metrics)

                rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                if loss_mode != "rollout_correction" and rollout_log_prob is not None:
                    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                    rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                        log_prob=log_prob,
                        rollout_log_prob=rollout_log_prob,
                        response_mask=response_mask,
                    )
                    micro_batch_metrics.update(rollout_corr_metrics)

                policy_loss = pg_loss
                if calculate_entropy and entropy is not None:
                    entropy_agg = agg_loss(
                        loss_mat=entropy,
                        loss_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                    )
                    micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                    if entropy_coeff != 0:
                        policy_loss -= entropy_agg * entropy_coeff

                actor_loss = policy_loss
                loss = actor_loss * loss_scale_factor

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                micro_batch_metrics["actor/pg_loss"] = pg_loss.detach().item() * loss_scale_factor
                micro_batch_metrics["opsd/actor_loss"] = actor_loss.detach().item()
                append_to_dict(metrics, micro_batch_metrics)

            grad_norm = self._optimizer_step()
            if torch.is_tensor(grad_norm):
                grad_norm = grad_norm.detach().item()
            append_to_dict(metrics, {"actor/grad_norm": float(grad_norm)})

    self.actor_optimizer.zero_grad()
    return metrics


class _OPSDWorkerMixin:
    def __init__(self, config: DictConfig, role: str, **kwargs):
        self.opsd_config = deepcopy(config.get("opsd", OmegaConf.create({})))
        opsd_enabled = bool(OmegaConf.select(self.opsd_config, "enable", default=False))
        if opsd_enabled and role == "actor_rollout":
            role = "actor_rollout_ref"
        super().__init__(config=config, role=role, **kwargs)

    @property
    def opsd_enabled(self) -> bool:
        return bool(OmegaConf.select(self.opsd_config, "enable", default=False))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()

        if self.opsd_enabled and self._is_actor:
            self.actor.update_policy = MethodType(_opsd_update_policy, self.actor)

        if self.opsd_enabled and self._is_ref:
            teacher_checkpoint_config = OmegaConf.create(
                {
                    "load_contents": ["model"],
                    "save_contents": ["model"],
                }
            )
            self.teacher_checkpoint_manager = FSDPCheckpointManager(
                model=self.ref_module_fsdp,
                optimizer=None,
                lr_scheduler=None,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_config=teacher_checkpoint_config,
            )

    def _copy_teacher_from_actor(self):
        if not self.opsd_enabled or not self._is_actor or not self._is_ref:
            return

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        ref_param_offload = self.config.ref.fsdp_config.get("param_offload", False)
        if ref_param_offload:
            load_fsdp_model_to_gpu(self.ref_module_fsdp)

        actor_module = getattr(self.actor_module_fsdp, "_fsdp_wrapped_module", self.actor_module_fsdp)
        teacher_module = getattr(self.ref_module_fsdp, "_fsdp_wrapped_module", self.ref_module_fsdp)
        actor_state = dict(_iter_named_state_tensors(actor_module))

        with torch.no_grad():
            for name, teacher_tensor in _iter_named_state_tensors(teacher_module):
                actor_tensor = actor_state.get(name)
                if actor_tensor is None:
                    continue
                teacher_tensor.copy_(_move_like(actor_tensor.detach(), teacher_tensor))

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        if ref_param_offload:
            offload_fsdp_model_to_cpu(self.ref_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reinit_teacher_from_actor(self):
        self._copy_teacher_from_actor()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        if not self.opsd_enabled or not self._is_ref:
            return

        teacher_local_path = _teacher_ckpt_path(local_path)
        teacher_remote_path = _teacher_ckpt_path(hdfs_path)
        self.teacher_checkpoint_manager.save_checkpoint(
            teacher_local_path,
            teacher_remote_path,
            global_step,
            max_ckpt_to_keep,
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        super().load_checkpoint(local_path, hdfs_path, del_local_after_load)
        if not self.opsd_enabled or not self._is_ref or local_path is None:
            return

        teacher_local_path = _teacher_ckpt_path(local_path)
        teacher_remote_path = _teacher_ckpt_path(hdfs_path)
        legacy_local_path = _legacy_teacher_ckpt_path(local_path)
        legacy_remote_path = _legacy_teacher_ckpt_path(hdfs_path)

        if teacher_local_path is not None and not os.path.exists(teacher_local_path):
            if legacy_local_path is not None and os.path.exists(legacy_local_path):
                teacher_local_path = legacy_local_path
                teacher_remote_path = legacy_remote_path
            else:
                raise FileNotFoundError(f"Missing teacher checkpoint: {teacher_local_path}")

        self.teacher_checkpoint_manager.load_checkpoint(
            teacher_local_path,
            teacher_remote_path,
            del_local_after_load,
        )


class OPSDActorRolloutRefWorker(_OPSDWorkerMixin, ActorRolloutRefWorker):
    pass


class OPSDAsyncActorRolloutRefWorker(_OPSDWorkerMixin, AsyncActorRolloutRefWorker):
    pass
