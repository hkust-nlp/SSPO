import hydra
from omegaconf import OmegaConf, open_dict
from rllm.agents.tool_agent import ToolAgent
from rllm.environments.tools.tool_env import ToolEnvironment

from agent_trainer import AgentTrainer

from tools import BrowseTool, RewardConfig, RewardLLMJudgerFn, SearchTool

QWEN3_SYSTEM_PROMPT = "You are a helpful assistant."


def _set_default(config, key: str, value):
    if OmegaConf.select(config, key, default=None) is None:
        OmegaConf.update(config, key, value, merge=False)


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    with open_dict(config):
        _set_default(config, "rllm.zero_var_filter", OmegaConf.create({}))
        _set_default(config, "rllm.zero_var_filter.enable", False)
        _set_default(config, "rllm.zero_var_filter.eps", 1e-8)
        if float(config.rllm.zero_var_filter.eps) < 0.0:
            raise ValueError("rllm.zero_var_filter.eps must be greater than or equal to 0")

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
        agent_class=ToolAgent,
        env_class=ToolEnvironment,
        config=config,
        agent_args=agent_args,
        env_args=env_args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
