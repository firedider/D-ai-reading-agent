"""PDF 解析工具 — 提取全文、分段、图表说明"""
from typing import Optional, Dict, List
import re
import os

import fitz  # pymupdf


class PDFParser:
    """PDF 文档解析器，支持结构化提取"""

    def __init__(self):
        pass

    def parse(self, pdf_path: str) -> Dict:
        """解析 PDF，返回结构化内容"""
        if not os.path.exists(pdf_path):
            return {"error": f"File not found: {pdf_path}"}

        doc = fitz.open(pdf_path)
        result = {
            "title": "",
            "authors": [],
            "abstract": "",
            "sections": [],
            "full_text": "",
            "references": [],
            "figures": [],
            "tables": [],
            "page_count": doc.page_count,
        }

        full_text_parts = []
        for page_num in range(min(doc.page_count, 50)):  # 最多50页
            page = doc[page_num]
            text = page.get_text("text")
            full_text_parts.append(text)

        full_text = "\n".join(full_text_parts)
        result["full_text"] = full_text

        # 提取标题（通常在第一页前几行）
        lines = full_text.strip().split("\n")
        result["title"] = self._extract_title(lines)

        # 提取摘要
        result["abstract"] = self._extract_abstract(full_text)

        # 提取章节
        result["sections"] = self._extract_sections(full_text)

        # 提取参考文献
        result["references"] = self._extract_references(full_text)

        doc.close()
        return result

    def parse_section(self, pdf_path: str, section_title: str) -> Optional[str]:
        """提取特定章节内容"""
        parsed = self.parse(pdf_path)
        for sec in parsed.get("sections", []):
            if section_title.lower() in sec["heading"].lower():
                return sec["content"]
        return None

    def _extract_title(self, lines: List[str]) -> str:
        for line in lines[:20]:
            stripped = line.strip()
            if len(stripped) > 20 and len(stripped) < 200:
                if not stripped.startswith(("http", "©", "arXiv", "Fig", "Table")):
                    return stripped
        return ""

    def _extract_abstract(self, text: str) -> str:
        patterns = [
            r"(?i)abstract\s*\n(.*?)(?=\n\s*\d+\.?\s+introduction|\n\s*introduction|\n\s*1\.?\s)",
            r"(?i)abstract\s*[—\-–:]\s*(.*?)(?=\n\s*\d+\.?\s+introduction|\n\s*introduction)",
            r"(?i)abstract\s*\n+(.*?)(?=\n\n)",
        ]
        for p in patterns:
            m = re.search(p, text, re.DOTALL)
            if m:
                return m.group(1).strip()[:3000]
        return text[:2000]

    def _extract_sections(self, text: str) -> List[Dict]:
        """基于标题模式分割章节"""
        sections = []
        # 匹配常见章节标题模式：1. Introduction, 2 Method, etc.
        pattern = r"(?m)^(?:\d+[\.\)]\s*)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*$"
        matches = list(re.finditer(pattern, text))

        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append({
                "heading": m.group(0).strip(),
                "content": text[start:end].strip()[:10000],
            })
        return sections

    def _extract_references(self, text: str) -> List[str]:
        """提取参考文献"""
        refs = []
        ref_patterns = [
            r"(?i)references?\s*\n(.*?)(?=\n\s*appendix|\Z)",
            r"(?i)references?\s*\n\[1\](.*?)(?=\Z)",
        ]
        for p in ref_patterns:
            m = re.search(p, text, re.DOTALL)
            if m:
                ref_text = m.group(1)
                ref_items = re.findall(r"\[(\d+)\]\s*(.*?)(?=\[\d+\]|\Z)", ref_text, re.DOTALL)
                refs = [{"index": int(idx), "text": t.strip()[:500]} for idx, t in ref_items]
                break
        return refs

    def extract_pages_range(self, pdf_path: str, start: int, end: int) -> str:
        """提取指定页码范围"""
        doc = fitz.open(pdf_path)
        texts = []
        for i in range(start, min(end, doc.page_count)):
            texts.append(doc[i].get_text("text"))
        doc.close()
        return "\n".join(texts)
