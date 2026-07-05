"""向量存储 — ChromaDB 封装。Demo 模式跳过下载，生产模式正常工作。"""
from typing import List, Dict, Optional
import os

DEMO = os.environ.get("DEMO_MODE", "").lower() in ("1", "true", "yes")
CHROMA_AVAILABLE = False
if not DEMO:
    try:
        import chromadb
        CHROMA_AVAILABLE = True
    except ImportError:
        pass


class VectorStore:
    def __init__(self, persist_path="./data/chroma_db", collection_name="papers", **kw):
        self._collection = None
        if CHROMA_AVAILABLE and not DEMO:
            os.makedirs(persist_path, exist_ok=True)
            try:
                client = chromadb.PersistentClient(
                    path=persist_path,
                    settings=chromadb.Settings(anonymized_telemetry=False),
                )
                self._collection = client.get_or_create_collection(
                    name=collection_name, metadata={"hnsw:space": "cosine"}
                )
            except Exception:
                pass

    def add_paper_chunks(self, paper_id, chunks, metadata=None):
        if self._collection is None: return
        ids = [f"{paper_id}_chunk_{i}" for i in range(len(chunks))]
        metas = [{"paper_id": paper_id, "chunk_index": i, **(metadata or {})} for i in range(len(chunks))]
        self._collection.add(documents=chunks, ids=ids, metadatas=metas)

    def search(self, query, paper_id=None, n_results=5):
        if self._collection is None: return []
        where = {"paper_id": paper_id} if paper_id else None
        r = self._collection.query(query_texts=[query], n_results=n_results, where=where)
        chunks = []
        if r.get("documents") and r["documents"][0]:
            for i, doc in enumerate(r["documents"][0]):
                chunks.append({"content": doc, "metadata": r["metadatas"][0][i] if r.get("metadatas") else {}, "distance": r["distances"][0][i] if r.get("distances") else 0})
        return chunks

    def get_paper_chunks(self, paper_id):
        if self._collection is None: return []
        r = self._collection.get(where={"paper_id": paper_id})
        return r.get("documents", [])

    def delete_paper(self, paper_id):
        if self._collection is None: return
        r = self._collection.get(where={"paper_id": paper_id})
        if r.get("ids"): self._collection.delete(ids=r["ids"])
