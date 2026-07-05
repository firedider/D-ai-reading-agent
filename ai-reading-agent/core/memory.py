"""Agent 记忆系统 — 短期/长期记忆、对话历史管理"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class MemoryEntry:
    """单条记忆"""
    role: str  # system | user | assistant | observation
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConversationMemory:
    """对话短期记忆（滑动窗口）"""

    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self.entries: List[MemoryEntry] = []

    def add(self, role: str, content: str, **metadata):
        self.entries.append(MemoryEntry(role=role, content=content, metadata=metadata))
        # 滑动窗口裁剪
        if len(self.entries) > self.max_turns * 2:
            self.entries = self.entries[-self.max_turns * 2 :]

    def add_user(self, content: str, **metadata):
        self.add("user", content, **metadata)

    def add_assistant(self, content: str, **metadata):
        self.add("assistant", content, **metadata)

    def add_observation(self, content: str, **metadata):
        self.add("observation", content, **metadata)

    def to_messages(self) -> List[Dict[str, str]]:
        return [{"role": e.role, "content": e.content} for e in self.entries]

    def clear(self):
        self.entries.clear()

    def last_n(self, n: int) -> List[Dict[str, str]]:
        return [{"role": e.role, "content": e.content} for e in self.entries[-n:]]


class AgentMemory:
    """Agent 长期记忆 — 结构化事实 + 向量检索"""

    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self.facts: Dict[str, Any] = {}  # key -> value
        self.paper_cache: Dict[str, Dict] = {}  # arxiv_id -> paper info
        self.summary_cache: Dict[str, str] = {}  # arxiv_id -> summary
        self.extraction_cache: Dict[str, Dict] = {}  # arxiv_id -> extracted info

    def remember_fact(self, key: str, value: Any):
        self.facts[key] = value

    def recall_fact(self, key: str) -> Optional[Any]:
        return self.facts.get(key)

    def cache_paper(self, arxiv_id: str, paper_info: Dict):
        self.paper_cache[arxiv_id] = paper_info

    def get_cached_paper(self, arxiv_id: str) -> Optional[Dict]:
        return self.paper_cache.get(arxiv_id)

    def cache_summary(self, arxiv_id: str, summary: str):
        self.summary_cache[arxiv_id] = summary

    def get_cached_summary(self, arxiv_id: str) -> Optional[str]:
        return self.summary_cache.get(arxiv_id)

    def cache_extraction(self, arxiv_id: str, extracted: Dict):
        self.extraction_cache[arxiv_id] = extracted

    def get_cached_extraction(self, arxiv_id: str) -> Optional[Dict]:
        return self.extraction_cache.get(arxiv_id)

    def snapshot(self) -> Dict:
        return {
            "namespace": self.namespace,
            "facts": self.facts,
            "paper_ids": list(self.paper_cache.keys()),
            "summary_ids": list(self.summary_cache.keys()),
        }

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), ensure_ascii=False, indent=2)
