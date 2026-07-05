"""全局配置管理"""
import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMProviderConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 4096

    def __post_init__(self):
        # 允许环境变量覆盖 provider 和 model
        env_provider = os.getenv("LLM_PROVIDER", "")
        if env_provider:
            self.provider = env_provider
        env_model = os.getenv("LLM_MODEL", "")
        if env_model:
            self.model = env_model

        if self.api_key is None:
            key_map = {
                "openai": "OPENAI_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "ollama": None,
            }
            self.api_key = os.getenv(key_map.get(self.provider, ""))
        if self.api_base is None:
            base_map = {
                "deepseek": "https://api.deepseek.com",
                "openai": None,
                "anthropic": None,
            }
            self.api_base = base_map.get(self.provider)


@dataclass
class Config:
    # LLM 配置：每个 Agent 可用不同的模型
    coordinator_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.2)
    )
    retrieval_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.5)
    )
    reading_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.1, max_tokens=8192)
    )
    summary_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.3, max_tokens=4096)
    )
    kg_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.2)
    )
    debate_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(temperature=0.7)
    )

    # 向量存储配置
    vector_db_path: str = "./data/chroma_db"
    embedding_model: str = "text-embedding-3-small"

    # 检索配置
    max_papers_search: int = 20
    max_papers_download: int = 5

    # 辩论引擎配置
    debate_rounds: int = 3
    debate_perspectives: list = field(
        default_factory=lambda: [
            "methodology_critic",
            "results_validator",
            "contribution_assessor",
            "limitation_analyst",
        ]
    )

    # 工作流通用配置
    enable_debate: bool = True
    enable_knowledge_graph: bool = True
    max_workflow_steps: int = 20


_config_instance: Optional[Config] = None


def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance


def set_config(config: Config):
    global _config_instance
    _config_instance = config
