"""
image_search.py — Moteur de recherche d'images par similarité visuelle (CLIP + FAISS).
Source : TP2.ipynb

Corrections majeures vs notebook original :
  - Credentials Kaggle lus depuis .env (plus de hardcoding)
  - Séparation claire Dataset / Embedder / Index
  - Recherche texte (text-to-image) ET image-to-image

Flux :
  Dataset ImageNet-mini (Kaggle) → CLIP encode → FAISS index → requête texte/image → top-K résultats
"""
import logging
import os
import pickle
import stat
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision import datasets, transforms

from src.config import Config
from src.embedder import CLIPEmbedder
from src.faiss_index import FaissIndex
from src.utils import get_logger

logger = get_logger(__name__)

_IMG_INDEX_PATH = Config.CACHE_PATH / "imagenet_faiss.bin"
_IMG_META_PATH  = Config.CACHE_PATH / "imagenet_metadata.pkl"


# ══════════════════════════════════════════════════════════════════════════════
# Gestion Kaggle (credentials sécurisés)
# ══════════════════════════════════════════════════════════════════════════════

class KaggleDownloader:
    """
    Télécharge un dataset Kaggle en utilisant les credentials du .env.
    Ne stocke jamais les credentials dans le code.
    """

    def __init__(self):
        if not Config.validate_kaggle():
            raise EnvironmentError(
                "Credentials Kaggle introuvables. "
                "Créer un fichier .env avec KAGGLE_USERNAME et KAGGLE_KEY."
            )

    def _write_kaggle_json(self) -> Path:
        """Crée kaggle.json avec permissions restreintes (600)."""
        import json

        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(exist_ok=True)
        config_file = kaggle_dir / "kaggle.json"

        with open(config_file, "w") as f:
            json.dump(
                {"username": Config.KAGGLE_USERNAME, "key": Config.KAGGLE_KEY}, f
            )
        os.chmod(config_file, stat.S_IREAD | stat.S_IWRITE)  # 600
        return config_file

    def download(self, dataset: str, dest: Path, unzip: bool = True) -> None:
        """
        Télécharge un dataset Kaggle.

        Args:
            dataset: Identifiant Kaggle (ex : ``"ifigotin/imagenet-mini"``).
            dest: Dossier de destination.
            unzip: Décompresser automatiquement.
        """
        self._write_kaggle_json()
        os.environ["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kaggle")

        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            logger.info("Téléchargement de %s vers %s…", dataset, dest)
            dest.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(dataset, path=str(dest), unzip=unzip, quiet=False)
            logger.info("✅ Dataset téléchargé.")
        except Exception as exc:
            raise RuntimeError(f"Échec du téléchargement Kaggle : {exc}") from exc


# ══════════════════════════════════════════════════════════════════════════════
# Moteur de recherche d'images
# ══════════════════════════════════════════════════════════════════════════════

class ImageSearchEngine:
    """
    Recherche d'images par similarité via CLIP + FAISS sur ImageNet-mini.

    Supporte :
      - Requête texte → images (``search_by_text``)
      - Requête image → images similaires (``search_by_image``)

    Args:
        data_path: Dossier racine du dataset ImageNet-mini.
        use_cache: Charge l'index depuis le cache si disponible.
    """

    def __init__(
        self,
        data_path: Path = Config.DATA_PATH,
        use_cache: bool = Config.USE_CACHE,
    ):
        Config.CACHE_PATH.mkdir(parents=True, exist_ok=True)
        self.data_path = data_path

        self.embedder = CLIPEmbedder(batch_size=Config.CLIP_BATCH_SIZE)
        self.index    = FaissIndex(dimension=Config.CLIP_EMBEDDING_DIM)
        self.classes: List[str] = []

        if use_cache and self.index.is_cached(_IMG_INDEX_PATH, _IMG_META_PATH):
            logger.info("Chargement de l'index depuis le cache…")
            self.index.load(_IMG_INDEX_PATH, _IMG_META_PATH)
            self._load_classes()
        else:
            self._build_index()

    def _ensure_dataset(self) -> None:
        """Télécharge le dataset si absent."""
        train_dir = self.data_path / "train"
        if not train_dir.exists():
            logger.info("Dataset absent — téléchargement via Kaggle…")
            KaggleDownloader().download(Config.KAGGLE_DATASET, self.data_path)

    def _load_classes(self) -> None:
        train_dir = self.data_path / "train"
        if train_dir.exists():
            self.classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())

    def _build_index(self) -> None:
        """Encode toutes les images et construit l'index FAISS."""
        self._ensure_dataset()

        transform = transforms.Compose([
            transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

        dataset = datasets.ImageFolder(str(self.data_path / "train"), transform=None)
        self.classes = dataset.classes
        logger.info("%d images dans %d classes.", len(dataset), len(self.classes))

        pil_images = []
        metadata   = []

        for path, label in dataset.imgs:
            try:
                img = Image.open(path).convert("RGB")
                pil_images.append(img)
                metadata.append({
                    "path": path,
                    "class": dataset.classes[label],
                    "label": label,
                })
            except Exception as exc:
                logger.warning("Image ignorée : %s — %s", path, exc)

        logger.info("Encodage de %d images…", len(pil_images))
        embeddings = self.embedder.encode_images(pil_images)

        self.index.build(embeddings, metadata)
        self.index.save(_IMG_INDEX_PATH, _IMG_META_PATH)
        logger.info("✅ Index sauvegardé.")

    # ── Recherche ─────────────────────────────────────────────────────────────

    def search_by_text(self, query: str, top_k: int = Config.TOP_K) -> List[Dict]:
        """
        Recherche des images correspondant à une description textuelle.

        Args:
            query: Requête texte (ex : ``"a golden retriever in a park"``).
            top_k: Nombre de résultats.

        Returns:
            Liste de dicts ``{path, class, score}``.
        """
        emb = self.embedder.encode_text(query)
        return self.index.search(emb[0], top_k=top_k)

    def search_by_image(self, image: Image.Image | str, top_k: int = Config.TOP_K) -> List[Dict]:
        """
        Recherche des images similaires à une image requête.

        Args:
            image: Image PIL ou chemin vers un fichier.
            top_k: Nombre de résultats.

        Returns:
            Liste de dicts ``{path, class, score}``.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        emb = self.embedder.encode_images([image])
        return self.index.search(emb[0], top_k=top_k)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recherche d'images CLIP+FAISS")
    parser.add_argument("--query", type=str, default="a cat sitting on a chair",
                        help="Requête texte")
    parser.add_argument("--image", type=str, default=None,
                        help="Chemin vers une image requête (image-to-image)")
    parser.add_argument("--top-k", type=int, default=Config.TOP_K)
    args = parser.parse_args()

    engine = ImageSearchEngine()

    if args.image:
        logger.info("Recherche image-to-image…")
        results = engine.search_by_image(args.image, top_k=args.top_k)
    else:
        logger.info("Recherche text-to-image : « %s »", args.query)
        results = engine.search_by_text(args.query, top_k=args.top_k)

    print(f"\nTop {args.top_k} résultats :")
    for i, r in enumerate(results, 1):
        print(f"  {i:2}. {r['class']:30s}  score={r['score']:.4f}  {r['path']}")
