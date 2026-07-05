"""统一 LLM 客户端 — 精简版（无 Demo，直接调 API）"""
import os, json, re
from typing import Optional, List, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from .config import LLMProviderConfig


class LLMClient:
    def __init__(self, config: LLMProviderConfig):
        self.config = config
        self._check_key()
        self._llm = self._build_llm()

    def _check_key(self):
        if not self.config.api_key:
            key_name = f"{self.config.provider.upper()}_API_KEY"
            raise RuntimeError(
                f"❌ 未设置 API Key！请在 .env 文件中设置 {key_name}=sk-xxx，"
                f"或在 Web 界面左侧填写 API Key。"
            )

    def _build_llm(self):
        kwargs = dict(temperature=self.config.temperature, max_tokens=self.config.max_tokens,
                      timeout=60, max_retries=1)
        if self.config.api_base:
            kwargs["base_url"] = self.config.api_base
        return ChatOpenAI(api_key=self.config.api_key, model=self.config.model, **kwargs)

    def invoke(self, messages, system_prompt=None):
        lc = self._build_lc(messages, system_prompt)
        try:
            return self._llm.invoke(lc).content
        except Exception as e:
            msg = str(e)
            if "401" in msg or "Unauthorized" in msg or "authentication" in msg.lower():
                raise RuntimeError(f"API Key 无效，请检查左侧填写的 Key 是否正确（需要 DeepSeek 的 sk- 开头密钥）")
            raise

    def invoke_with_json(self, messages, system_prompt=None, json_schema=None):
        extra = "Respond with valid JSON only. No markdown."
        full = (system_prompt or "") + "\n" + extra
        return self.invoke(messages, full)

    def _build_lc(self, messages, system_prompt):
        lc = []
        if system_prompt: lc.append(SystemMessage(content=system_prompt))
        for m in messages:
            role, content = m.get("role", "user"), m.get("content", "")
            if role == "system": lc.append(SystemMessage(content=content))
            elif role == "assistant": lc.append(AIMessage(content=content))
            else: lc.append(HumanMessage(content=content))
        return lc
