"""AI 主理人 — 对话式 6 Agent 调度面板"""
import os, sys, tempfile, re, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from datetime import datetime
import streamlit as st

from agents.all_agents import SearchAgent, ReaderAgent, SummaryAgent, DebateAgent, ReviewAgent, QAAgent, ReflectionAgent
from agents.report_exporter import export_report
from core.config import set_config

INTENT_MAP = {
    "search":["搜索","检索","找","搜","相关"],
    "read":["阅读","读","分析","提取","解析"],
    "summary":["摘要","总结","概括","归纳","要点"],
    "debate":["辩论","评审","审查","质疑"],
    "review":["综述","文献","review","survey","概览"],
    "qa":["问答","提问","请问","问题","问","？","什么","怎么","如何","多少","哪个","为什么","是谁","是什么"],
    "all":["全部","所有","都","全","完整","全流程","all"],
}

def parse(text):
    t = text.lower()
    if any(k in t for k in INTENT_MAP["all"]):
        return ["search","read","summary","debate","review"]
    # 先检查是否是纯问答
    if any(w in t for w in INTENT_MAP["qa"]):
        return ["qa"]
    r = [k for k,kw in INTENT_MAP.items() if k not in ("all","qa") and any(w in t for w in kw)]
    return r if r else ["search","read","summary"]

def safe_run(container, name, fn):
    try:
        return fn()
    except Exception as e:
        with container.chat_message("assistant"):
            st.error(f"❌ {name} 执行失败: {str(e)[:300]}")
        return {"error": str(e)[:300]}

def run_agents(agents, container, pdf_path):
    steps = {}
    if "search" in agents:
        with container.chat_message("assistant"): st.info("🔍 检索助手中...")
        sr = safe_run(container, "检索助手", lambda: SearchAgent().run(pdf_path))
        steps["retrieval"] = sr
        if not sr.get("error"):
            with container.chat_message("assistant"): st.success(f"✅ 找到 {len(sr.get('papers',[]))} 篇相关论文")

    if any(a in agents for a in ["read","summary","debate","review"]):
        if "read" in agents:
            with container.chat_message("assistant"): st.info("📖 阅读助手中...")
            rd = safe_run(container, "阅读助手", lambda: ReaderAgent().run(pdf_path))
            steps["reading"] = rd
            if not rd.get("error"):
                with container.chat_message("assistant"): st.success(f"✅ 《{rd.get('title','?')[:40]}》已解析")
        else:
            steps["reading"] = {}

    if "summary" in agents:
        with container.chat_message("assistant"): st.info("📝 摘要助手中...")
        ext = steps.get("reading",{}).get("extraction", steps.get("reading")) if steps.get("reading") else {}
        sm = safe_run(container, "摘要助手", lambda: SummaryAgent().run(ext))
        steps["summary"] = sm
        if not sm.get("error"):
            with container.chat_message("assistant"): st.success(f"✅ {sm.get('one_liner','')[:60]}...")

        # Self-RAG 自反思
        with container.chat_message("assistant"): st.info("🔄 自反思助手中 — 对照原文核查摘要质量...")
        refl = safe_run(container, "自反思助手", lambda: ReflectionAgent().run(pdf_path, sm))
        steps["reflection"] = refl
        if not refl.get("error"):
            with container.chat_message("assistant"): st.success("✅ 自反思完成 — 摘要已修正")

    if "debate" in agents and not steps.get("reading",{}).get("error"):
        with container.chat_message("assistant"): st.info("⚔️ 辩论评审团中...")
        ext = steps["reading"].get("extraction", steps["reading"]) if steps.get("reading") else {}
        db = safe_run(container, "辩论评审团", lambda: DebateAgent().run(ext))
        steps["debate"] = db
        if not db.get("error"):
            with container.chat_message("assistant"): st.success(f"✅ 评分 {db.get('consensus',{}).get('overall_score','?')}/10")

    if "review" in agents:
        with container.chat_message("assistant"): st.info("📚 综述助手中...")
        rv = safe_run(container, "综述助手", lambda: ReviewAgent().run(
            steps.get("retrieval",{}).get("papers",[]), steps.get("reading",{}).get("title","")))
        steps["review"] = rv
        if not rv.get("error"):
            with container.chat_message("assistant"): st.success("✅ 文献综述完成")

    st.session_state.last_res = {"stages": steps}
    with container.chat_message("assistant"):
        st.success("🎉 全部完成！")
        s = steps.get("summary",{}); ret = steps.get("retrieval",{})
        db2 = steps.get("debate",{}); rv2 = steps.get("review",{})
        if s:
            st.markdown("---"); st.markdown("### 📝 摘要（Self-RAG 增强）")
            refl = steps.get("reflection",{})
            if refl and refl.get("revised_summary"):
                st.info(f"💬 {refl.get('revised_summary','')[:300]}")
            else:
                st.info(f"💬 {s.get('one_liner','')}")
            st.write(f"**背景**: {s.get('background','')}")
            st.write(f"**方法**: {s.get('method_summary','')}")
            for c in s.get('contributions',[]): st.write(f"• {c}")
            st.write(f"**局限**: {s.get('limitations','')}")

            # 自反思卡片
            if refl:
                st.markdown("---")
                st.markdown("#### 🔄 自反思报告 (Self-RAG)")
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("准确性", f"{refl.get('accuracy_score','?')}/10")
                col_b.metric("完整性", f"{refl.get('completeness_score','?')}/10")
                col_c.metric("简洁性", f"{refl.get('brevity_score','?')}/10")
                if refl.get("factual_issues"):
                    st.markdown("**🔴 事实准确性问题**")
                    for fi in refl["factual_issues"]:
                        st.caption(f"• {fi.get('original','')} → {fi.get('issue','')}")
                if refl.get("missing_points"):
                    st.markdown("**🟡 遗漏信息**")
                    for mp in refl["missing_points"]:
                        st.caption(f"• {mp}")
                if refl.get("suggestions"):
                    st.info(f"💡 {refl.get('suggestions','')}")
        if ret:
            st.markdown("---"); st.markdown("### 🔍 检索对比实验")
            comp = ret.get("comparison",{})
            if comp:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("DPR 稠密语义", f"{comp.get('rag_total',len(ret.get('papers',[])))} 篇", delta=f"均分 {comp.get('rag_avg_score',0):.3f}")
                c2.metric("关键词检索", f"{comp.get('kw_total','?')} 篇", delta=f"均分 {comp.get('kw_avg_score',0):.3f}")
                c3.metric("重叠率", f"{comp.get('jaccard',0):.1%}")
                c4.metric("胜出", comp.get("winner","?"))
                if comp.get("judge_reason"):
                    st.info(f"⚖️ LLM 裁判: {comp['judge_reason']}")
                if comp.get("conclusion"):
                    st.caption(comp["conclusion"])

                # 两路结果对比
                col_rag, col_kw = st.columns(2)
                with col_rag:
                    st.markdown("**RAG 语义检索**")
                    for i,p in enumerate(ret.get("papers",[])[:5]):
                        st.caption(f"{i+1}. {p.get('title','')[:60]} [{p.get('score',0):.2f}]")
                with col_kw:
                    st.markdown("**关键词检索**")
                    kw_list = ret.get("path_b_keyword",[])
                    for i,p in enumerate(kw_list[:5]):
                        hits = p.get("keyword_hits",0); total = p.get("total_keywords",1)
                        st.caption(f"{i+1}. {p.get('title','')[:60]} [{hits}/{total}]")
            else:
                st.write(f"**关键词**: {', '.join(ret.get('keywords',[]))}")
                for i,p in enumerate(ret.get("papers",[])):
                    st.markdown(f"{i+1}. **{p.get('title','')}** — {p.get('venue','')} ({p.get('year','')}) [相似度: {p.get('score',0):.2f}]")
        if db2:
            st.markdown("---"); st.markdown("### ⚔️ 辩论评审")
            analyses = db2.get("analyses",{})
            if analyses:
                col1, col2 = st.columns(2)
                with col1:
                    a = analyses.get("methodology",{})
                    st.markdown("**🔬 方法论评审**")
                    st.metric("评分", f"{a.get('score','?')}/10")
                    if a.get("strengths"):
                        st.markdown("**优点**")
                        for x in a["strengths"]: st.caption(f"✅ {x}")
                    if a.get("weaknesses"):
                        st.markdown("**缺点**")
                        for x in a["weaknesses"]: st.caption(f"⚠️ {x}")
                    if a.get("critical_questions"):
                        st.markdown("**质疑**")
                        for x in a["critical_questions"]: st.caption(f"❓ {x}")
                with col2:
                    a = analyses.get("results",{})
                    st.markdown("**📊 结果审查**")
                    st.metric("评分", f"{a.get('score','?')}/10")
                    if a.get("strengths"):
                        st.markdown("**优点**")
                        for x in a["strengths"]: st.caption(f"✅ {x}")
                    if a.get("weaknesses"):
                        st.markdown("**缺点**")
                        for x in a["weaknesses"]: st.caption(f"⚠️ {x}")
                    if a.get("critical_questions"):
                        st.markdown("**质疑**")
                        for x in a["critical_questions"]: st.caption(f"❓ {x}")
            cons = db2.get("consensus",{})
            if cons.get("summary"):
                st.markdown("**📋 共识总结**")
                st.info(cons.get("summary",""))
        if rv2:
            st.markdown("---"); st.markdown("### 📚 文献综述")
            st.write(rv2.get('overview',''))
            st.write(f"**研究空白**: {', '.join(rv2.get('research_gaps',[]))}")
            st.write(f"**未来方向**: {', '.join(rv2.get('future_directions',[]))}")

def main():
    st.set_page_config(page_title="AI 主理人", page_icon="🤖", layout="wide")
    st.markdown("""
    <style>
    * { font-family: 'Microsoft YaHei', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    .stApp { background: #ffffff; }
    body, p, span, div, label { color: #333 !important; }
    [data-testid="stChatMessage"] { background: #f8f9fa !important; border-radius: 18px !important; padding: 18px !important; margin: 10px 0 !important; border: 1px solid #e0e0e0 !important; }
    .stChatInput { background: #f8f9fa !important; border: 1px solid #d0d0d0 !important; border-radius: 16px !important; }
    .stChatInput textarea { color: #333 !important; }
    [data-testid="stSidebar"] { background: #f8f9fa; border-right:1px solid #e0e0e0; }
    [data-testid="stSidebar"] * { color: #333 !important; }
    h1 { color: #1a1a1a !important; }
    .stMetric { background: #f8f9fa; border-radius:10px; padding:12px; }
    </style>
    """, unsafe_allow_html=True)

    for k in ["msgs","pdf_path","last_res"]:
        if k not in st.session_state: st.session_state[k] = [] if k == "msgs" else None

    with st.sidebar:
        st.markdown("### 🤖 AI 主理人")
        provider = st.selectbox("模型服务", ["deepseek","openai"], key="prov")
        model = st.text_input("模型名", "deepseek-chat" if provider=="deepseek" else "gpt-4o", key="model_name")
        api_key = st.text_input("API Key", type="password", key="api_key", placeholder="必填 · sk-...")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            os.environ["DEEPSEEK_API_KEY"] = api_key
            os.environ["LLM_PROVIDER"] = provider
            os.environ["LLM_MODEL"] = model
            set_config(None)
        if not api_key:
            st.warning("⚠️ 请填写 API Key 后再使用")
        st.divider()
        uf = st.file_uploader("📄 上传论文", type=["pdf"], key="pdf_up", label_visibility="collapsed")
        if uf:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                f.write(uf.read())
            st.session_state.pdf_path = f.name
            st.success(f"✅ 已就绪: {uf.name[:30]}")
        st.divider()
        st.caption("可用助手: 🔍检索 · 📖阅读 · 📝摘要 · ⚔️辩论 · 📚综述 · 💬问答")
        if st.session_state.last_res:
            st.divider()
            st.caption("↓ 报告已展示在下方")
            if st.button("🔄 清空对话 开始新任务", use_container_width=True):
                st.session_state.msgs = []
                st.session_state.last_res = None
                st.rerun()

    st.markdown('<h1 style="text-align:center">🤖 AI 学术主理人</h1>', unsafe_allow_html=True)
    st.caption("上传论文，告诉我你需要的——我会调度 AI 助手团队为你工作。")

    if not st.session_state.msgs:
        st.session_state.msgs.append({"role":"assistant","content":
            "👋 你好！我是你的 AI 主理人。\n\n**第一步**：左侧填 API Key + 上传 PDF\n**第二步**：告诉我——\n"
            "- 「帮我**全部分析**一遍」\n- 「帮我**检索**相关论文」\n- 「帮我**总结**这篇论文」\n- 「这篇论文用了什么**数据**？」\n\n我会自动调度合适的助手。"})

    for msg in st.session_state.msgs:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])

    prompt = st.chat_input("对主理人说点什么...")
    if prompt:
        st.session_state.msgs.append({"role":"user","content":prompt})
        with st.chat_message("user"): st.markdown(prompt)
        if not st.session_state.pdf_path:
            with st.chat_message("assistant"): st.warning("⚠️ 请先在左侧上传 PDF")
        elif not os.environ.get("OPENAI_API_KEY"):
            with st.chat_message("assistant"): st.warning("⚠️ 请先在左侧填写 API Key")
        else:
            agents = parse(prompt)
            if agents == ["qa"]:
                with st.chat_message("assistant"): st.info("💬 问答助手中...")
                try: result = QAAgent().run(st.session_state.pdf_path, prompt)
                except Exception as e: result = {"answer":f"❌ {str(e)[:200]}","confidence":"N/A"}
                st.session_state.msgs.append({"role":"assistant","content":f"💬 {result.get('answer','')}"})
                with st.chat_message("assistant"):
                    st.markdown(f"💬 {result.get('answer','')}")
                    st.caption(f"置信度: {result.get('confidence','')}")
                    for fq in result.get("followup_questions",[]): st.caption(f"→ {fq}")
            else:
                names = {"search":"🔍检索","read":"📖阅读","summary":"📝摘要","debate":"⚔️辩论","review":"📚综述"}
                desc = " → ".join(names[a] for a in agents)
                st.session_state.msgs.append({"role":"assistant","content":f"收到！调度 {len(agents)} 位助手: {desc}"})
                with st.chat_message("assistant"): st.markdown(f"收到！调度 {len(agents)} 位助手: {desc}")
                run_agents(agents, st, st.session_state.pdf_path)

if __name__ == "__main__":
    main()
