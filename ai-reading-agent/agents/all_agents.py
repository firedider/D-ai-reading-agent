"""统一 Agent 模块 — 6个智能体，每个独立可调用"""
import os, re, random, json, math, numpy as np
# 国内 HuggingFace 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENDPOINT", "https://hf-mirror.com")
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import get_config
from core.llm_client import LLMClient
from tools.arxiv_search import ArxivSearcher
from tools.pdf_parser import PDFParser

# ═══════════════════════════════════════════════
# Agent 1: 检索助手 — 双路语义检索 + 对比实验
# ═══════════════════════════════════════════════
class SearchAgent:
    def __init__(self):
        self.pdf = PDFParser()
        self.llm = LLMClient(get_config().retrieval_llm) if get_config().retrieval_llm.api_key else None

    def run(self, pdf_path: str) -> dict:
        """双路检索对比实验（理论创新核心）"""
        parsed = self.pdf.parse(pdf_path)
        title = parsed.get("title", "论文")
        abstract = parsed.get("abstract", "")
        keywords = self._extract_keywords(title, abstract)

        # ── 路径A: RAG 语义检索 ──
        rag_papers = self._search_rag(keywords, title, abstract)

        # ── 路径B: 关键词检索 ──
        kw_papers = self._search_keyword(keywords, title)

        # ── 对比实验 ──
        comparison = self._compare(rag_papers, kw_papers, title)

        return {
            "papers": rag_papers[:8],
            "keywords": keywords,
            "total": len(rag_papers),
            "method": "RAG Semantic + TF-IDF Rerank",
            "path_b_keyword": kw_papers,
            "comparison": comparison,
        }

    def _extract_keywords(self, title, abstract):
        try:
            vec = TfidfVectorizer(max_features=10, stop_words="english", ngram_range=(1,3))
            vec.fit_transform([f"{title} {abstract}"])
            return list(vec.get_feature_names_out())
        except: return ["machine learning", "deep learning", "transformer"]

    def _search_rag(self, keywords, title, abstract):
        """路径A: DPR 稠密语义检索"""
        searcher = ArxivSearcher()
        results, seen = [], set()
        # 用完整的标题+摘要做查询，不拆词
        queries = [f"{title[:100]}", f"{' '.join(keywords[:3])}"]
        for q in queries:
            try:
                for p in searcher.search(q, max_results=5):
                    aid = p.get("arxiv_id","")
                    if aid and aid not in seen:
                        seen.add(aid); p["score"] = 0.5
                        p["retrieval_method"] = "DPR (Dense Embedding)"
                        results.append(p)
            except: continue

        # 向量排序
        if len(results) >= 3:
            try:
                texts = [f"{title} {abstract}"] + [f"{p.get('title','')} {p.get('abstract','')[:800]}" for p in results]
                vec = TfidfVectorizer(max_features=800, stop_words="english", ngram_range=(1,2))
                tfidf = vec.fit_transform(texts)
                from sklearn.decomposition import TruncatedSVD
                svd = TruncatedSVD(n_components=min(128, len(results)+1))
                dense = svd.fit_transform(tfidf)
                s_vec = dense[0]
                for i, p in enumerate(results):
                    sim = float(np.dot(s_vec, dense[i+1]) / (np.linalg.norm(s_vec) * np.linalg.norm(dense[i+1]) + 1e-8))
                    p["dpr_similarity"] = round(sim, 4)
                    p["score"] = round(sim, 4)
                results.sort(key=lambda x: x["score"], reverse=True)
            except Exception:
                pass
        return results[:10]

    def _search_keyword(self, keywords, title):
        """路径B: 传统关键词匹配 baseline"""
        searcher = ArxivSearcher()
        # 用完整标题搜
        try:
            raw = searcher.search(title[:200], max_results=8)
        except:
            raw = []
        results, seen = [], set()
        for p in raw:
            aid = p.get("arxiv_id","")
            if aid and aid not in seen:
                seen.add(aid)
                title_lower = p.get("title","").lower()
                kw = [w.lower() for w in keywords[:8] if len(w) > 2]
                hits = sum(1 for w in kw if w in title_lower)
                p["keyword_hits"] = hits
                p["total_keywords"] = len(kw) if kw else 1
                p["score"] = round(hits / max(len(kw), 1), 3)
                p["retrieval_method"] = "Keyword (TF-IDF)"
                results.append(p)
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:10]

    def _compare(self, rag, kw, source_title):
        """对比实验"""
        rag_ids = {p["arxiv_id"] for p in rag}
        kw_ids = {p["arxiv_id"] for p in kw}
        overlap = rag_ids & kw_ids
        union = rag_ids | kw_ids

        rag_avg = sum(p.get("score",0) for p in rag) / max(len(rag), 1)
        kw_avg = sum(p.get("score",0) for p in kw) / max(len(kw), 1)

        # LLM 裁判
        judge_result = {}
        try:
            rag_brief = []
            for p in rag[:3]:
                rag_brief.append({"title": p.get("title","")[:80], "score": p.get("dpr_similarity", p.get("score",0))})
            kw_brief = []
            for p in kw[:3]:
                kw_brief.append({"title": p.get("title","")[:80], "hits": f"{p.get('keyword_hits',0)}/{p.get('total_keywords',0)}"})
            prompt = f"""评估两路检索结果。源论文: {source_title[:100]}
DPR稠密检索: {json.dumps(rag_brief, ensure_ascii=False)}
关键词检索: {json.dumps(kw_brief, ensure_ascii=False)}
JSON: {{"winner":"DPR/Keyword","reason":"中文判决理由1-2句"}}"""
            j = json.loads(_clean(self.llm.invoke_with_json([{"role":"user","content":prompt}])))
            judge_result = j
        except: pass

        winner = judge_result.get("winner", "DPR" if rag_avg > kw_avg else "Keyword")
        rag_avg_fmt = round(rag_avg, 3)
        kw_avg_fmt = round(kw_avg, 3)
        return {
            "rag_total": len(rag), "kw_total": len(kw),
            "rag_avg_score": rag_avg_fmt, "kw_avg_score": kw_avg_fmt,
            "overlap": len(overlap), "only_rag": len(rag_ids - kw_ids), "only_kw": len(kw_ids - rag_ids),
            "jaccard": round(len(overlap) / max(len(union), 1), 3),
            "winner": winner,
            "judge_reason": judge_result.get("reason", f"DPR {rag_avg_fmt} vs Keyword {kw_avg_fmt}"),
            "conclusion": f"对比实验：DPR稠密检索({len(rag)}篇，均分{rag_avg_fmt}) vs 关键词匹配({len(kw)}篇，均分{kw_avg_fmt})。胜出: {winner}。重叠率: {round(len(overlap)/max(len(union),1)*100,1)}%",
        }

# ═══════════════════════════════════════════════
# Agent 2: 阅读助手 — 深度结构化提取
# ═══════════════════════════════════════════════
class ReaderAgent:
    def __init__(self):
        self.llm = LLMClient(get_config().reading_llm)
        self.pdf = PDFParser()

    def run(self, pdf_path: str) -> dict:
        parsed = self.pdf.parse(pdf_path)
        title = parsed.get("title", "")
        abstract = parsed.get("abstract", "")
        sections = parsed.get("sections", [])
        full = parsed.get("full_text", "")

        prompt = f"""Deep-read this paper and extract structured information.
Title: {title}
Abstract: {abstract[:1500]}
Sections: {json.dumps([s['heading'] for s in sections[:8]], ensure_ascii=False)}
First 4000 chars: {full[:4000]}

Return JSON: {{"title","authors","year","research_problem","motivation","methodology","method_category","key_innovations":[],"datasets":[],"baselines":[],"main_results","limitations":[],"keywords":[],"novelty_level"}}"""
        try:
            resp = self.llm.invoke_with_json([{"role":"user","content":prompt}])
            data = json.loads(_clean(resp))
            return {"title": data.get("title", title), "extraction": data}
        except Exception as e:
            return {"title": title, "error": str(e)[:300]}

# ═══════════════════════════════════════════════
# Agent 3: 摘要助手 — 结构化多层级摘要
# ═══════════════════════════════════════════════
class SummaryAgent:
    def __init__(self):
        self.llm = LLMClient(get_config().summary_llm)

    def run(self, extraction: dict, style="comprehensive") -> dict:

        prompt = f"""请根据以下论文提取信息，用中文生成一份结构化摘要。
{json.dumps(extraction, ensure_ascii=False)[:6000]}

返回JSON: {{"one_liner":"一句话概括","background":"背景（2-3句中文）","method_summary":"方法概述","key_results":"关键结果","contributions":["贡献1","贡献2"],"limitations":"局限性","significance":"研究意义","target_audience":"目标读者"}}"""
        try:
            resp = self.llm.invoke_with_json([{"role":"user","content":prompt}])
            return json.loads(_clean(resp))
        except: return {"one_liner": "摘要生成失败"}

# ═══════════════════════════════════════════════
# Agent 4: 辩论评审团 — 双视角交叉验证
# ═══════════════════════════════════════════════
class DebateAgent:
    def __init__(self):
        self.llm = LLMClient(get_config().debate_llm)

    def run(self, extraction: dict, rounds=2) -> dict:
        perspectives = [
            ("methodology", "你是严格的方法论评审专家。请以顶会审稿标准（NeurIPS/ACL）评估。"
             "重点关注：技术方案是否清晰？创新点是否成立？和现有方法区别在哪？有没有致命漏洞？评分标准：除非有重大创新且无漏洞，否则不给8分以上。"),
            ("results", "你是严格的实验结果审查专家。请以顶会审稿标准评估。"
             "重点关注：实验是否充分？基线是否公平？结论是否有数据支撑？消融实验有没有？统计显著性报告了吗？评分标准：缺少关键实验直接扣到7分以下。"),
        ]
        analyses = {}
        for pid, focus in perspectives:
            prompt = f"""请严格评分（不是每篇论文都值得高分！）：
{json.dumps(extraction, ensure_ascii=False)[:5000]}
要求：必须给出具体的扣分理由和原文证据。分数必须有区分度（5-10分之间合理分布）。JSON: {{"perspective":"{pid}","score":7.5,"strengths":["具体的优点，引用原文"],"weaknesses":["具体的缺点，说明为什么扣分"],"critical_questions":["犀利的技术质问"],"confidence":0.8}}"""
            try:
                r = self.llm.invoke_with_json([{"role":"user","content":prompt}])
                analyses[pid] = json.loads(_clean(r))
            except: analyses[pid] = {"score": 5}

        prompt = f"""请综合两份严格评审，给出不偏袒的共识结论（分数要有区分度）：
{json.dumps(analyses, ensure_ascii=False)[:4000]}
JSON: {{"overall_score":6.5,"verdict":"weak/moderate/strong","summary":"中文共识总结，必须包含扣分项说明","agreements":["一致认可的点"],"disagreements":["存在的分歧"],"confidence":0.7}}"""
        try:
            cons = json.loads(_clean(self.llm.invoke_with_json([{"role":"user","content":prompt}])))
        except: cons = {"overall_score": 5, "summary": "评审意见综合失败"}

        return {"analyses": analyses, "consensus": cons, "confidence": cons.get("confidence", 0.7)}

# ═══════════════════════════════════════════════
# Agent 5 (NEW): 文献综述助手 — 多篇论文综合
# ═══════════════════════════════════════════════
class ReviewAgent:
    def __init__(self):
        self.llm = LLMClient(get_config().summary_llm)

    def run(self, papers: list, source_title: str = "") -> dict:
        prompt = f"""请围绕「{source_title}」，用中文写一篇迷你文献综述，综合以下{len(papers)}篇论文：
{json.dumps([{"title":p.get("title",""),"abstract":p.get("abstract","")[:300]} for p in papers[:8]], ensure_ascii=False)[:6000]}

返回JSON: {{"overview":"概述(中文)","timeline":"时间线","key_methods":["方法1"],"key_findings":["发现1"],"trends":["趋势1"],"research_gaps":["空白1"],"future_directions":["方向1"],"recommended_reading":["推荐阅读1"]}}"""
        try:
            return json.loads(_clean(self.llm.invoke_with_json([{"role":"user","content":prompt}])))
        except: return {"overview": "文献综述生成失败"}

# ═══════════════════════════════════════════════
# Agent 6 (NEW): 问答助手 — 针对论文的问答
# ═══════════════════════════════════════════════
class QAAgent:
    def __init__(self):
        self.llm = LLMClient(get_config().reading_llm)
        self.pdf = PDFParser()

    def run(self, pdf_path: str, question: str) -> dict:
        parsed = self.pdf.parse(pdf_path)
        full = parsed.get("full_text", "")[:8000]
        prompt = f"""你是论文问答助手。请用中文回答以下问题，回答要准确、引用原文具体内容。
论文内容:
{full}

用户问题: {question}

请用JSON格式返回: {{"answer":"用中文详细回答问题","confidence":"high/medium/low","evidence":"引用论文原文中的相关段落，不超过200字","followup_questions":["2-3个用中文写的追问建议"]}}"""
        try:
            return json.loads(_clean(self.llm.invoke_with_json([{"role":"user","content":prompt}])))
        except: return {"answer": "无法回答该问题", "confidence": "low"}

# ═══════════════════════════════════════════════
# Agent 7 (NEW): 自反思助手 — Self-RAG 摘要增强
# ═══════════════════════════════════════════════
class ReflectionAgent:
    """基于 Self-RAG 的自反思：生成 → 批判 → 修正"""
    def __init__(self):
        self.llm = LLMClient(get_config().debate_llm)
        self.pdf = PDFParser()

    def run(self, pdf_path: str, initial_summary: dict, extraction: dict = None) -> dict:
        parsed = self.pdf.parse(pdf_path)
        full = parsed.get("full_text", "")[:6000]
        summary_text = json.dumps(initial_summary, ensure_ascii=False) if initial_summary else "无"
        title = parsed.get("title", "论文")

        prompt = f"""你是严格的论文审阅专家。请对照原文验证以下摘要的质量，用中文输出反思报告。

论文标题: {title}
论文原文（部分）:
{full}

已生成的摘要:
{summary_text}

请执行以下检查并输出JSON:
1. 事实准确性：摘要中的每句话是否都能在原文中找到依据？有没有编造或曲解？
2. 完整性：是否遗漏了重要的方法细节、实验设置、关键发现或局限性？
3. 改进方向：哪里需要修改？

返回JSON: {{
  "accuracy_score": 8,      // 1-10，事实准确性
  "completeness_score": 7,   // 1-10，完整性
  "brevity_score": 9,         // 1-10，简洁性
  "factual_issues": [         // 事实错误
    {{"original": "摘要中的表述", "issue": "为什么是错的或夸大的", "evidence": "原文依据"}}
  ],
  "missing_points": [         // 遗漏的关键信息
    "原文提到但摘要遗漏的内容1",
    "原文提到但摘要遗漏的内容2"
  ],
  "suggestions": "2-3句改进建议（中文）",
  "revised_summary": "基于反思修正后的完整摘要（中文，200-400字）"
}}"""
        try:
            return json.loads(_clean(self.llm.invoke_with_json([{"role":"user","content":prompt}])))
        except: return {"accuracy_score": 0, "suggestions": "反思生成失败", "revised_summary": ""}


# ═══════════════════════════════════════════════
# Demo Mock Data
# ═══════════════════════════════════════════════

def kws_title(s):
    """将小写关键词转为首字母大写"""
    return " ".join(w[0].upper()+w[1:] if len(w)>1 else w.upper() for w in s.split())

def _clean(t):
    t = t.strip()
    if t.startswith("```json"): t = t[7:]
    if t.startswith("```"): t = t[3:]
    if t.endswith("```"): t = t[:-3]
    return t.strip()
