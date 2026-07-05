# 学术论文速读助手

> 2026 NLP课程期末考核 | AI Agent For AI Reading  
> **两人项目** — 组长(阅读摘要+前端) | 组员(检索Agent+对比实验)

---

## 🎯 做什么

上传一篇PDF论文 → 系统自动：

1. **双路检索** → RAG语义检索 vs 传统关键词检索，自动对比实验
2. **结构化阅读** → 提取：研究问题/方法/实验/局限
3. **摘要生成** → 结构化摘要(背景→方法→实验→结论)
4. **辩论增强（可选）** → 双视角交叉审阅，提升理解质量

应用端：Streamlit Web，3个Tab — 一键速读 | 检索对比 | 辩论增强

---

## 🚀 5分钟跑起来

```bash
cd ai-reading-agent
pip install -r requirements.txt

# 复制 .env.example → .env，填入 API Key

# 启动 Web 界面
python main.py web
# 打开 http://localhost:8501，上传PDF即可
```

---

## 📂 项目结构

```
ai-reading-agent/
├── agents/
│   ├── coordinator.py          # 轻量编排器 (组长)
│   ├── retrieval_agent.py      # 双路检索 + 对比实验 (组员) ⭐理论创新
│   ├── reading_agent.py        # 论文精读提取 (组长)
│   ├── summarization_agent.py  # 结构化摘要 (组长)
│   └── debate_engine.py        # 双视角辩论增强 (组长)
├── core/
│   ├── config.py               # 配置 (支持OpenAI/DeepSeek/Anthropic)
│   ├── llm_client.py           # 多Provider统一调用
│   └── memory.py               # 记忆系统
├── tools/
│   ├── pdf_parser.py           # PDF解析
│   ├── arxiv_search.py         # ArXiv检索API
│   ├── semantic_scholar.py     # Semantic Scholar API
│   └── vector_store.py         # ChromaDB向量存储
├── frontend/
│   └── app.py                  # Streamlit Web前端 (组长)
├── main.py                     # CLI入口
├── papers_recommendation.md    # 论文推荐 (一人一篇)
└── README.md
```

---

## 🧠 学术创新点

### 创新1 (组员)：RAG语义检索 vs 关键词检索对比实验

- 复现 DPR (Dense Passage Retrieval, Karpukhin et al., EMNLP 2020) 的核心思想
- 双路对比：语义向量相似度 vs TF-IDF关键词匹配
- LLM作为裁判评估两路质量
- 输出量化指标：召回数/重叠率/LLM偏好

### 创新2 (组长)：双视角辩论增强理解

- 参考 Multiagent Debate (Du et al., NeurIPS 2023)
- Methodology Reviewer + Results Examiner 交叉质询
- 2轮辩论收敛 → 生成更高质量共识摘要
- 提供置信度评分和辩论增益说明

---

## 👥 分工

| 组长 (Person A) | 组员 (Person B) |
|------|------|
| Reading Agent (论文精读) | Retrieval Agent (双路检索) |
| Summarization Agent (摘要) | Vector Store (ChromaDB) |
| Debate Engine (辩论引擎) | 对比实验设计 |
| Coordinator (流程编排) | RAG论文复现落地 |
| Streamlit 前端 | 检索评估指标 |

---

## 📊 评分对应

| 评分项 | 占比 | 体现 |
|--------|------|------|
| 选题 | 20% | AI Agent For AI Reading — "学术论文速读"场景具体 |
| 工作量 | 30% | 5 Agent + 4 工具 + Web前端 + 对比实验 |
| 完成度 | 30% | 上传PDF → 检索 → 阅读 → 摘要 → 辩论 全链路 |
| 学术创新 | 20% | 双路检索对比实验 + 辩论增强（两个创新点） |

---

## ⚠️ 说明

本项目代码在 AI 工具 (Claude) 辅助下完成，所有代码经人工审查，小组对最终成果负责。
