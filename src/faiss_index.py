"""
faiss_index.py — Wrapper FAISS : construction, persistance, recherche.

Utilisé par FaceSearchEngine (TP1) et ImageSearchEngine (TP2).
Supporte le produit scalaire (IndexFlatIP) sur vecteurs L2-normalisés = cosine similarity.
"""
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.utils import get_logger

logger = get_logger(__name__)


class FaissIndex:
    """
    Index FAISS avec persistance disque et métadonnées associées.

    Args:
        dimension: Dimension des vecteurs (512 pour CLIP ViT-B/32).
        metric: ``"ip"`` (produit scalaire / cosine sur vecteurs normalisés) ou ``"l2"``.
    """

    def __init__(self, dimension: int = 512, metric: str = "ip"):
        self.dimension = dimension
        self.metric = metric
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []

    # ── Construction ──────────────────────────────────────────────────────────

    def build(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """
        Construit l'index depuis un tableau d'embeddings et une liste de métadonnées.

        Args:
            embeddings: Array float32 (N, dimension) — doit être L2-normalisé si metric="ip".
            metadata: Liste de N dicts avec les infos associées (nom, path, label, etc.).
        """
        assert embeddings.shape[0] == len(metadata), "Mismatch embeddings / metadata."
        assert embeddings.dtype == np.float32, "FAISS requiert float32."

        if self.metric == "ip":
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

        self.index.add(embeddings)
        self.metadata = metadata
        logger.info("✅ Index FAISS construit — %d vecteurs, metric=%s", len(metadata), self.metric)

    # ── Recherche ─────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Recherche les top_k voisins les plus proches.

        Args:
            query_embedding: Vecteur float32 (1, dimension) ou (dimension,).
            top_k: Nombre de résultats à retourner.

        Returns:
            Liste de dicts avec clés ``score`` et tout le contenu de la métadonnée.
        """
        if self.index is None:
            raise RuntimeError("Index non construit. Appeler build() ou load() d'abord.")

        q = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            entry = dict(self.metadata[idx])
            entry["score"] = float(score)
            results.append(entry)
        return results

    # ── Persistance ───────────────────────────────────────────────────────────

    def save(self, index_path: str | Path, metadata_path: str | Path) -> None:
        """Sauvegarde l'index FAISS et les métadonnées sur disque."""
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info("Index sauvegardé → %s | Metadata → %s", index_path, metadata_path)

    def load(self, index_path: str | Path, metadata_path: str | Path) -> None:
        """Charge l'index FAISS et les métadonnées depuis disque."""
        self.index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        logger.info("Index chargé — %d vecteurs", self.index.ntotal)

    def is_cached(self, index_path: str | Path, metadata_path: str | Path) -> bool:
        """Retourne True si les deux fichiers de cache existent."""
        return Path(index_path).exists() and Path(metadata_path).exists()
