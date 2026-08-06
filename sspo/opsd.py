import hydra
from omegaconf import OmegaConf, open_dict

from agent_trainer import AgentTrainer
from browse import BrowseTool
from reward_fn import RewardConfig, RewardLLMJudgerFn
from search import SearchTool
from tool_feedback_runtime import FeedbackToolAgent, FeedbackToolEnvironment

QWEN3_SYSTEM_PROMPT = "You are a helpful assistant."


def _set_default(config, key: str, value):
    if OmegaConf.select(config, key, default=None) is None:
        OmegaConf.update(config, key, value, merge=False)


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    with open_dict(config):
        if OmegaConf.select(config, "opsd", default=None) is None:
            config.opsd = OmegaConf.create({})

        _set_default(config, "opsd.enable", True)
        _set_default(config, "opsd.teacher_reinit_interval", 0)
        _set_default(config, "opsd.step_beta", 1.0)
        _set_default(config, "opsd.step_clip_eps", 0.2)
        _set_default(config, "opsd.correct_reward_threshold", 1.0)
        _set_default(config, "opsd.zero_var_filter", OmegaConf.create({}))
        _set_default(config, "opsd.zero_var_filter.enable", False)
        _set_default(config, "opsd.zero_var_filter.eps", 1e-8)
        if int(config.opsd.teacher_reinit_interval) < 0:
            raise ValueError("opsd.teacher_reinit_interval must be greater than or equal to 0")
        if float(config.opsd.step_beta) < 0.0:
            raise ValueError("opsd.step_beta must be greater than or equal to 0")
        if not 0.0 <= float(config.opsd.step_clip_eps) < 1.0:
            raise ValueError("opsd.step_clip_eps must be in [0, 1)")
        if float(config.opsd.correct_reward_threshold) < 0.0:
            raise ValueError("opsd.correct_reward_threshold must be greater than or equal to 0")
        if float(config.opsd.zero_var_filter.eps) < 0.0:
            raise ValueError("opsd.zero_var_filter.eps must be greater than or equal to 0")

        _set_default(config, "trainer.use_legacy_worker_impl", "enable")
        if config.trainer.use_legacy_worker_impl == "disable":
            raise ValueError("workspace/opsd++v2 targets verl==0.6.1 legacy workers; trainer.use_legacy_worker_impl=disable is unsupported")
        config.critic.enable = False
        config.algorithm.adv_estimator = "grpo"
        config.algorithm.use_kl_in_reward = False
        config.actor_rollout_ref.actor.use_kl_loss = False
        config.actor_rollout_ref.actor.entropy_coeff = 0.0
        config.actor_rollout_ref.opsd = OmegaConf.create(OmegaConf.to_container(config.opsd, resolve=True))

    tool_map = {
        "search": SearchTool,
        "browse": BrowseTool,
    }

    env_args = {
        "max_steps": config.rllm.agent.max_steps,
        "tool_map": tool_map,
        "reward_fn": RewardLLMJudgerFn(RewardConfig()),
    }
    agent_args = {
        "system_prompt": QWEN3_SYSTEM_PROMPT,
        "tool_map": tool_map,
        "parser_name": "qwen",
    }

    trainer = AgentTrainer(
        agent_class=FeedbackToolAgent,
        env_class=FeedbackToolEnvironment,
        config=config,
        agent_args=agent_args,
        env_args=env_args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
