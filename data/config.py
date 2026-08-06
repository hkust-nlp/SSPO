import os


GLOBAL_CONFIG = {
    "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
    "OPENAI_BASE_URL": os.environ.get("OPENAI_BASE_URL", ""),
    "DEEPSEEK_API_KEY": os.environ.get("DEEPSEEK_API_KEY", ""),
    "DEEPSEEK_BASE_URL": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "model_explore_model": os.environ.get("MODEL_EXPLORE_MODEL", "deepseek-reasoner"),
    "search_url": os.environ.get("SEARCH_URL", "https://google.serper.dev/search"),
    "SERPER_API_KEY": os.environ.get("SERPER_API_KEY", ""),
    "traj_model": os.environ.get("TRAJ_MODEL", "openai/gpt-oss-120b"),
    "traj_base_url": os.environ.get("TRAJ_BASE_URL", "http://localhost:8000/v1"),
    "traj_api_key": os.environ.get("TRAJ_API_KEY", "EMPTY"),
    "judge_model": os.environ.get("JUDGE_MODEL", "deepseek-v3.2"),
    "browse_model": os.environ.get("BROWSE_MODEL", ""),
    "jina_api_key": os.environ.get("JINA_API_KEY", ""),
}

