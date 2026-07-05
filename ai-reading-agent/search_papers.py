import sys; sys.path.insert(0,'.')
from tools.arxiv_search import ArxivSearcher
s = ArxivSearcher()

print("=== 组长: 精确标题搜索 ===")
for q in ["Improving Factuality Reasoning Multiagent Debate",
          "Self-RAG Learning Retrieve Generate Critique",
          "Co-STORM collaborative multi-agent knowledge synthesis",
          "Chain of Agents long context",
          "LLMLingua compressing prompts"]:
    print(f"\n--- {q[:50]} ---")
    for p in s.search(q, max_results=2):
        print(f"  {p['title'][:120]}")
        print(f"  ArXiv: {p['arxiv_id']} | {p.get('published','')[:10]}")

print("\n=== 组员: DPR 论文 ===")
for p in s.search("Dense Passage Retrieval Open Domain Question Answering Karpukhin", max_results=3):
    print(f"  {p['title'][:120]}")
    print(f"  ArXiv: {p['arxiv_id']} | {p.get('published','')[:10]}")
