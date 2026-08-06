import os
import socket
import sys
from collections.abc import Callable
from pprint import pprint
from typing import Any, Literal

import ray
from rllm.data import Dataset

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)


class AgentTrainer:
    def __init__(
        self,
        workflow_class: type | None = None,
        workflow_args: dict[str, Any] | None = None,
        agent_class: type | None = None,
        env_class: type | None = None,
        agent_args: dict[str, Any] | None = None,
        env_args: dict[str, Any] | None = None,
        config: dict[str, Any] | list[str] | None = None,
        train_dataset: Dataset | None = None,
        val_dataset: Dataset | None = None,
        backend: Literal["verl"] = "verl",
        agent_run_func: Callable | None = None,
    ):
        assert backend == "verl", f"Unsupported backend: {backend}"

        self.workflow_class = workflow_class
        self.workflow_args = workflow_args or {}
        self.agent_class = agent_class
        self.env_class = env_class
        self.agent_args = agent_args or {}
        self.env_args = env_args or {}
        self.agent_run_func = agent_run_func
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.backend = backend

        if train_dataset is not None and self.config is not None and hasattr(self.config, "data"):
            self.config.data.train_files = train_dataset.get_verl_data_path()
        if val_dataset is not None and self.config is not None and hasattr(self.config, "data"):
            self.config.data.val_files = val_dataset.get_verl_data_path()

    def train(self):
        self._train_verl()

    def _train_verl(self):
        import ray

        from rllm.trainer.verl.ray_runtime_env import get_ppo_ray_runtime_env

        if not ray.is_initialized():
            from rllm.trainer.ray_init_utils import get_ray_init_settings

            ray_init_settings = get_ray_init_settings(self.config)
            ray.init(runtime_env=get_ppo_ray_runtime_env(), **ray_init_settings)

        runner = TaskRunner.remote()
        ray.get(
            runner.run.remote(
                config=self.config,
                workflow_class=self.workflow_class,
                workflow_args=self.workflow_args,
                agent_class=self.agent_class,
                env_class=self.env_class,
                agent_args=self.agent_args,
                env_args=self.env_args,
                agent_run_func=self.agent_run_func,
            )
        )


@ray.remote(num_cpus=1)
class TaskRunner:
    def run(
        self,
        config,
        workflow_class=None,
        workflow_args=None,
        agent_class=None,
        env_class=None,
        agent_args=None,
        env_args=None,
        agent_run_func=None,
    ):
        from omegaconf import OmegaConf
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.reward import load_reward_manager
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager
        from verl.trainer.ppo.utils import Role
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.fs import copy_to_local

        from agent_zero_var_trainer import ZeroVarAgentPPOTrainer

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        try:
            OmegaConf.register_new_resolver("mul", lambda x, y: int(x) * int(y))
        except ValueError:
            pass
        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config))

        if workflow_class is not None or agent_run_func is not None:
            raise NotImplementedError("workspace/rl only supports agent/env training path")

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        del processor

        ray_worker_group_cls = RayWorkerGroup
        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            assert config.critic.strategy in {"fsdp", "fsdp2"}
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

            use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
            if use_legacy_worker_impl in ["auto", "enable"]:
                from verl.workers.fsdp_workers import CriticWorker
            elif use_legacy_worker_impl == "disable":
                from verl.workers.roles import CriticWorker
            else:
                raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

            actor_rollout_cls = (
                AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            )
        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = (
                AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            )
        else:
            raise NotImplementedError

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_fn = load_reward_manager(config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {}))
        val_reward_fn = load_reward_manager(config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {}))
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        if env_class is None:
            from rllm.trainer.env_agent_mappings import ENV_CLASS_MAPPING

            env_class = ENV_CLASS_MAPPING[config.rllm.env.name]
        if agent_class is None:
            from rllm.trainer.env_agent_mappings import AGENT_CLASS_MAPPING

            agent_class = AGENT_CLASS_MAPPING[config.rllm.agent.name]

        env_args = env_args or {}
        agent_args = agent_args or {}
        if config.rllm.env.get("env_args") is not None:
            env_args.update(config.rllm.env.get("env_args"))
        if config.rllm.agent.get("agent_args") is not None:
            agent_args.update(config.rllm.agent.get("agent_args"))

        trainer = ZeroVarAgentPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            env_class=env_class,
            agent_class=agent_class,
            env_args=env_args,
            agent_args=agent_args,
        )

        trainer.init_workers()
        try:
            trainer.fit_agent()
        finally:
            trainer.shutdown()
