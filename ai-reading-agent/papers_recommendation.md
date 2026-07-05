# 期末考核论文推荐

> 2 篇 CCF-A 顶会论文，一人一篇，技术需落地到系统

---

## 组员（检索 Agent）: Dense Retrieval

### 主推：DPR
| 项 | 内容 |
|----|------|
| 标题 | **Dense Passage Retrieval for Open-Domain Question Answering** |
| 作者 | Karpukhin et al. |
| 会议 | EMNLP 2020 |
| ArXiv | `2004.04906` |
| 引用 | 4000+ |

**核心 idea：** 双塔 BERT 把 query 和 passage 编码到稠密向量空间，点积算相似度。首次证明稠密检索超越 BM25。

**系统落地：** 你的 `SearchAgent` 用 TF-IDF 向量化 + ArXiv 检索，可对比 DPR 的稠密向量方案做对比实验。检索结果的分值和排序就是落地证据。

---

### 备选：Self-RAG
| 项 | 内容 |
|----|------|
| 标题 | **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** |
| 作者 | Asai et al. |
| 会议 | ICLR 2024 |
| ArXiv | `2310.11511` |

**核心 idea：** 让 LLM 在生成过程中自我反思并按需检索。按需调用 retriever，自我批判修正。

**系统落地：** 阅读+摘要的流程中，Agent 可在生成摘要后自检完整性、决定是否需要补充检索。

---

## 组长（阅读/摘要/辩论 Agent）: Multi-Agent / RAG

### 主推：LLMLingua
| 项 | 内容 |
|----|------|
| 标题 | **LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models** |
| 作者 | Jiang et al. |
| 会议 | EMNLP 2023 |
| ArXiv | `2310.05736` |

**核心 idea：** 用小模型压缩长 prompt，保留关键信息的同时大幅降低 token 开销。在长文档任务上效率提升 3-5x。

**系统落地：** 你的 `ReaderAgent` 需要把 PDF 全文喂给 LLM——LLMLingua 的技术可做 prompt 压缩优化，减小 token 消耗和延迟。

---

## 📥 下载论文

```bash
# 用你自己的系统下载
python main.py run "2004.04906" --agents search   # 下载 DPR
python main.py run "2310.11511" --agents search   # 下载 Self-RAG
python main.py run "2310.05736" --agents search   # 下载 LLMLingua
```

或直接浏览器访问 `https://arxiv.org/pdf/2004.04906` 等。

---

## 🎯 汇报对应

| 评分项 | 组员 | 组长 |
|--------|------|------|
| 论文方向 | RAG / Dense Retrieval | 长文本压缩 / RAG |
| 对应系统 | SearchAgent (向量检索) | ReaderAgent + SummaryAgent |
| 落地证据 | 检索结果排序 + 对比实验 | LLM 输入优化 + token 节约 |
| 推荐首选 | DPR (2004.04906) | LLMLingua (2310.05736) |
