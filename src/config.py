"""
config.py — Configuration centralisée. Lit les secrets depuis .env (jamais en dur dans le code).

Créer un fichier .env à la racine du projet :
    KAGGLE_USERNAME=ton_username
    KAGGLE_KEY=ta_clé_api
    LM_STUDIO_URL=http://localhost:1234/v1/chat/completions
    LM_STUDIO_MODEL=dolphin-2.1-mistral-7b
"""
import os
import torch
from pathlib import Path

# ── Chargement .env (optionnel) ────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv non installé — les variables d'env système sont utilisées


# ══════════════════════════════════════════════════════════════════════════════
# Classe de configuration unique partagée par tous les modules
# ══════════════════════════════════════════════════════════════════════════════
class Config:

    # ── Device ────────────────────────────────────────────────────────────────
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ── CLIP ──────────────────────────────────────────────────────────────────
    CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
    CLIP_EMBEDDING_DIM: int = 512
    CLIP_BATCH_SIZE: int = 32
    IMAGE_SIZE: int = 224
    TOP_K: int = 10

    # ── LM Studio (TP1 — Reconnaissance faciale + RAG) ────────────────────────
    LM_STUDIO_URL: str = os.getenv(
        "LM_STUDIO_URL", "http://localhost:1234/v1/chat/completions"
    )
    LM_STUDIO_MODEL: str = os.getenv(
        "LM_STUDIO_MODEL", "dolphin-2.1-mistral-7b"
    )
    LM_STUDIO_SYSTEM_PROMPT: str = (
        "Vous êtes un assistant expert en reconnaissance faciale. "
        "Fournissez des réponses précises basées sur l'analyse visuelle. "
        "Si l'identité n'est pas certaine, mentionnez-le clairement."
    )

    # ── Kaggle (TP2 — CLIP Search sur ImageNet-mini) ─────────────────────────
    # Les credentials sont lus depuis .env — jamais hardcodés ici.
    KAGGLE_USERNAME: str = os.getenv("KAGGLE_USERNAME", "")
    KAGGLE_KEY: str = os.getenv("KAGGLE_KEY", "")
    KAGGLE_DATASET: str = "ifigotin/imagenet-mini"

    # ── Chemins ──────────────────────────────────────────────────────────────
    DATA_PATH: Path     = Path("./data")
    CACHE_PATH: Path    = Path("./data/cache")
    EMBEDDINGS_FILE: Path = CACHE_PATH / "embeddings.npy"
    METADATA_FILE: Path   = CACHE_PATH / "metadata.pkl"

    # ── LFW (TP1 — Face dataset) ──────────────────────────────────────────────
    LFW_MIN_FACES: int = 70
    LFW_RESIZE: float  = 0.4

    # ── FAISS ────────────────────────────────────────────────────────────────
    FAISS_INDEX_FILE: Path = CACHE_PATH / "faiss_index.bin"

    # ── Misc ─────────────────────────────────────────────────────────────────
    USE_CACHE: bool = True
    NUM_WORKERS: int = min(4, os.cpu_count() or 1)
    SUPPORTED_IMG_EXT: tuple = (".png", ".jpg", ".jpeg", ".webp")

    @classmethod
    def validate_kaggle(cls) -> bool:
        """Vérifie que les credentials Kaggle sont disponibles."""
        if not cls.KAGGLE_USERNAME or not cls.KAGGLE_KEY:
            print(
                "⚠️  Credentials Kaggle manquants.\n"
                "   Créer un fichier .env avec :\n"
                "     KAGGLE_USERNAME=...\n"
                "     KAGGLE_KEY=..."
            )
            return False
        return True

    @classmethod
    def validate_lm_studio(cls) -> bool:
        """Ping rapide pour vérifier que LM Studio est accessible."""
        import requests
        try:
            r = requests.get(
                cls.LM_STUDIO_URL.replace("/chat/completions", "/models"),
                timeout=2,
            )
            return r.status_code == 200
        except Exception:
            return False
