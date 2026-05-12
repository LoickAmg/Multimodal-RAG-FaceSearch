"""
face_search.py — Moteur de recherche faciale (RAG multimodal).
Source : TP1.ipynb

Flux :
  Image requête → CLIP embed → FAISS top-K → LM Studio (Dolphin/Mistral) → réponse enrichie

Le LLM reçoit les top-K noms trouvés et génère une réponse contextuelle.
Si LM Studio est hors ligne, retourne les résultats bruts sans enrichissement.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import requests
from PIL import Image

from src.config import Config
from src.embedder import CLIPEmbedder
from src.faiss_index import FaissIndex
from src.utils import get_logger

logger = get_logger(__name__)

# Chemins de cache spécifiques à la reconnaissance faciale
_FACE_INDEX_PATH = Config.CACHE_PATH / "face_faiss.bin"
_FACE_META_PATH  = Config.CACHE_PATH / "face_metadata.pkl"


class FaceSearchEngine:
    """
    Système de reconnaissance faciale basé sur CLIP + FAISS + LLM.

    Utilise le dataset LFW (Labeled Faces in the Wild) comme base de connaissance.

    Args:
        use_cache: Si True, charge l'index depuis le disque si disponible.
    """

    def __init__(self, use_cache: bool = Config.USE_CACHE):
        Config.CACHE_PATH.mkdir(parents=True, exist_ok=True)

        self.embedder = CLIPEmbedder()
        self.index    = FaissIndex(dimension=Config.CLIP_EMBEDDING_DIM)
        self._names: List[str] = []

        if use_cache and self.index.is_cached(_FACE_INDEX_PATH, _FACE_META_PATH):
            logger.info("Chargement de l'index facial depuis le cache…")
            self.index.load(_FACE_INDEX_PATH, _FACE_META_PATH)
        else:
            self._build_from_lfw()

    # ── Construction ──────────────────────────────────────────────────────────

    def _build_from_lfw(self) -> None:
        """Charge LFW, encode toutes les images et construit l'index FAISS."""
        from sklearn.datasets import fetch_lfw_people

        logger.info("Chargement du dataset LFW…")
        try:
            lfw = fetch_lfw_people(
                min_faces_per_person=Config.LFW_MIN_FACES,
                resize=Config.LFW_RESIZE,
                color=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Impossible de charger LFW : {exc}") from exc

        images_np = lfw.images
        names     = lfw.target_names
        labels    = lfw.target

        logger.info("%d images chargées pour %d personnes.", len(images_np), len(names))

        embeddings = self.embedder.encode_images(images_np)

        metadata = [
            {"name": names[label], "label": int(label), "idx": i}
            for i, label in enumerate(labels)
        ]
        self.index.build(embeddings, metadata)
        self._names = list(names)

        self.index.save(_FACE_INDEX_PATH, _FACE_META_PATH)
        logger.info("Index facial sauvegardé.")

    # ── Recherche ─────────────────────────────────────────────────────────────

    def search(
        self,
        query_image: Image.Image | np.ndarray,
        top_k: int = Config.TOP_K,
    ) -> List[Dict]:
        """
        Recherche les visages les plus similaires à l'image requête.

        Args:
            query_image: Image PIL ou numpy (H, W, 3).
            top_k: Nombre de résultats.

        Returns:
            Liste de dicts ``{name, score, label, idx}``.
        """
        if isinstance(query_image, np.ndarray):
            query_image = Image.fromarray(
                (query_image * 255).astype(np.uint8) if query_image.max() <= 1.0
                else query_image.astype(np.uint8)
            )
        emb = self.embedder.encode_images([query_image])
        return self.index.search(emb[0], top_k=top_k)

    # ── RAG — enrichissement LLM ──────────────────────────────────────────────

    def query_with_llm(
        self,
        query_image: Image.Image,
        top_k: int = 5,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> str:
        """
        Recherche faciale + enrichissement par LM Studio.

        Args:
            query_image: Image requête.
            top_k: Résultats passés au LLM comme contexte.
            max_tokens: Tokens max générés.
            temperature: Température du LLM.

        Returns:
            Réponse textuelle du LLM ou résumé des résultats bruts si LM Studio hors ligne.
        """
        results = self.search(query_image, top_k=top_k)

        # Contexte formaté pour le LLM
        context = "\n".join(
            f"  {i+1}. {r['name']} (score : {r['score']:.3f})"
            for i, r in enumerate(results)
        )
        prompt = (
            f"Voici les {top_k} personnes les plus similaires détectées :\n"
            f"{context}\n\n"
            "Analysez ces résultats et identifiez la personne la plus probable. "
            "Justifiez votre réponse en vous basant sur les scores de similarité."
        )

        if not Config.validate_lm_studio():
            logger.warning("LM Studio hors ligne — retour des résultats bruts.")
            return f"Top résultats (LM Studio indisponible) :\n{context}"

        payload = {
            "model": Config.LM_STUDIO_MODEL,
            "messages": [
                {"role": "system", "content": Config.LM_STUDIO_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = requests.post(
                Config.LM_STUDIO_URL,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            logger.error("Erreur LM Studio : %s", exc)
            return f"[Erreur LLM] {exc}\n\nRésultats bruts :\n{context}"


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse, matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Recherche faciale CLIP+FAISS+LLM")
    parser.add_argument("--image", type=str, help="Chemin vers une image requête")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    engine = FaceSearchEngine()

    if args.image:
        img = Image.open(args.image).convert("RGB")
        if args.no_llm:
            results = engine.search(img, top_k=args.top_k)
            for r in results:
                print(f"  {r['name']:30s}  score={r['score']:.4f}")
        else:
            answer = engine.query_with_llm(img, top_k=args.top_k)
            print("\n── Réponse du modèle ──")
            print(answer)
    else:
        # Demo sur une image aléatoire du dataset
        from sklearn.datasets import fetch_lfw_people
        lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.4, color=True)
        idx = 0
        img = Image.fromarray((lfw.images[idx] * 255).astype(np.uint8))
        print(f"Image test : {lfw.target_names[lfw.target[idx]]}")
        results = engine.search(img, top_k=5)
        for r in results:
            print(f"  {r['name']:30s}  {r['score']:.4f}")
