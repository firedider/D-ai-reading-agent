"""学术论文速读助手 — CLI + Web 入口"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from agents.all_agents import SearchAgent, ReaderAgent, SummaryAgent, DebateAgent, ReviewAgent


def cmd_run(pdf_path: str, agents: list, output: str = None):
    """命令行直接跑 Agent，输出 JSON 结果"""
    if not os.path.exists(pdf_path):
        print(f"❌ 文件不存在: {pdf_path}")
        return

    results = {}
    print(f"📄 论文: {pdf_path}")
    print(f"🤖 调度: {len(agents)} 个助手")

    if "search" in agents:
        print("\n🔍 检索中...")
        r = SearchAgent().run(pdf_path)
        results["retrieval"] = r
        print(f"   ✅ 找到 {len(r.get('papers',[]))} 篇论文")

    if "read" in agents:
        print("\n📖 阅读中...")
        r = ReaderAgent().run(pdf_path)
        results["reading"] = r
        print(f"   ✅ 标题: {r.get('title','')[:60]}")

    if "summary" in agents:
        print("\n📝 摘要中...")
        ext = results.get("reading", {}).get("extraction", results.get("reading", {}))
        r = SummaryAgent().run(ext)
        results["summary"] = r
        print(f"   ✅ {r.get('one_liner','')[:80]}")

    if "debate" in agents:
        print("\n⚔️ 辩论中...")
        ext2 = results.get("reading", {}).get("extraction", results.get("reading", {}))
        r = DebateAgent().run(ext2)
        results["debate"] = r
        cons = r.get("consensus", {})
        print(f"   ✅ 评分: {cons.get('overall_score','?')}/10")

    if "review" in agents:
        print("\n📚 综述中...")
        papers = results.get("retrieval", {}).get("papers", [])
        r = ReviewAgent().run(papers, results.get("reading", {}).get("title", ""))
        results["review"] = r
        print(f"   ✅ 趋势: {', '.join(r.get('trends',[]))}")

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n💾 已保存: {output}")
    else:
        print("\n" + "=" * 60)
        s = results.get("summary", {})
        if s:
            print(f"📝 一句话: {s.get('one_liner','')}")
            print(f"背景: {s.get('background','')}")
            print(f"贡献: {', '.join(s.get('contributions',[]))}")


def cmd_web(port=8501):
    """启动 Web 界面"""
    import subprocess
    from agents.report_exporter import export_report  # pre-import to verify
    fp = Path(__file__).parent / "frontend" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(fp), "--server.port", str(port)])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="学术论文速读助手")
    sp = p.add_subparsers(dest="cmd")

    ap = sp.add_parser("run", help="分析论文")
    ap.add_argument("pdf", help="PDF路径")
    ap.add_argument("--agents", default="all", help="要运行的Agent: search,read,summary,debate,review 逗号分隔，或 all")
    ap.add_argument("--output", "-o", help="保存JSON路径")

    wp = sp.add_parser("web", help="启动Web界面")
    wp.add_argument("--port", type=int, default=8501)

    args = p.parse_args()

    if args.cmd == "web":
        cmd_web(args.port)
    elif args.cmd == "run":
        agents = ["search","read","summary","debate","review"] if args.agents == "all" else args.agents.split(",")
        cmd_run(args.pdf, agents, args.output)
    else:
        # 默认启动 Web
        cmd_web(8501)
