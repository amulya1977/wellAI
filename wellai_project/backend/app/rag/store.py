from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

try:
    import chromadb
except ImportError:
    chromadb = None
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.models import EvidenceItem


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
SEED_FILE = DATA_DIR / "seed_sources.json"
RUNTIME_FILE = DATA_DIR / "runtime_documents.json"
CHROMA_DIR = DATA_DIR / "chroma_db"


class EvidenceStore:
    def __init__(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR)) if chromadb else None
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        self.documents = self._load_documents()
        self.collection = None
        self._rebuild()

    def _load_documents(self) -> List[dict]:
        docs = json.loads(SEED_FILE.read_text(encoding="utf-8"))
        if RUNTIME_FILE.exists():
            try:
                docs.extend(json.loads(RUNTIME_FILE.read_text(encoding="utf-8")))
            except Exception:
                pass
        return docs

    def _rebuild(self) -> None:
        texts = [d["text"] for d in self.documents]
        matrix = self.vectorizer.fit_transform(texts).toarray().astype(float)

        self.matrix = matrix
        if self.client is None:
            self.collection = None
            return

        try:
            self.client.delete_collection("wellai_evidence")
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name="wellai_evidence",
            metadata={"hnsw:space": "cosine"},
        )

        self.collection.add(
            ids=[d["id"] for d in self.documents],
            documents=texts,
            metadatas=[
                {
                    "title": d["title"],
                    "organization": d["organization"],
                    "year": int(d["year"]),
                    "url": d.get("url", ""),
                }
                for d in self.documents
            ],
            embeddings=matrix.tolist(),
        )

    def query(self, query: str, k: int = 6) -> List[EvidenceItem]:
        vector = self.vectorizer.transform([query]).toarray().astype(float)[0]
        n = min(k, len(self.documents))
        if self.collection is None:
            qn = np.linalg.norm(vector)
            dn = np.linalg.norm(self.matrix, axis=1)
            denom = np.maximum(dn * max(qn, 1e-12), 1e-12)
            sims = (self.matrix @ vector) / denom
            order = np.argsort(-sims)[:n]
            return [
                EvidenceItem(
                    id=self.documents[i]["id"],
                    title=self.documents[i]["title"],
                    organization=self.documents[i]["organization"],
                    year=int(self.documents[i]["year"]),
                    url=self.documents[i].get("url", ""),
                    text=self.documents[i]["text"],
                    relevance=round(float(max(0.0, min(1.0, sims[i]))), 3),
                )
                for i in order
            ]

        result = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        items: List[EvidenceItem] = []
        for i in range(len(result["ids"][0])):
            distance = float(result["distances"][0][i])
            relevance = max(0.0, min(1.0, 1.0 - distance))
            md = result["metadatas"][0][i]
            items.append(
                EvidenceItem(
                    id=result["ids"][0][i],
                    title=md["title"],
                    organization=md["organization"],
                    year=int(md["year"]),
                    url=md.get("url", ""),
                    text=result["documents"][0][i],
                    relevance=round(relevance, 3),
                )
            )
        return items

    def add_document(self, filename: str, text: str) -> int:
        clean = " ".join(text.split())
        if not clean:
            return 0
        runtime = []
        if RUNTIME_FILE.exists():
            try:
                runtime = json.loads(RUNTIME_FILE.read_text(encoding="utf-8"))
            except Exception:
                runtime = []

        idx = len(runtime) + 1
        runtime.append(
            {
                "id": f"upload_{idx}_{abs(hash(filename)) % 100000}",
                "title": filename,
                "organization": "User-uploaded evidence",
                "year": 2026,
                "url": "",
                "text": clean[:50000],
            }
        )
        RUNTIME_FILE.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        self.documents = self._load_documents()
        self._rebuild()
        return len(clean)
