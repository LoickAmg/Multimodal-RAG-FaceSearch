"""
embedder.py — Encodeur CLIP partagé pour la recherche faciale (TP1) et la recherche d'images (TP2).

Responsabilité unique : transformer images ou textes en vecteurs L2-normalisés de dimension 512.
"""
import logging
from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.config import Config
from src.utils import get_logger

logger = get_logger(__name__)


class CLIPEmbedder:
    """
    Encodeur CLIP threadable et réutilisable.

    Utilisé par :
      - ``FaceSearchEngine`` (TP1)
      - ``ImageSearchEngine`` (TP2)

    Args:
        model_name: Modèle CLIP HuggingFace (défaut : ``openai/clip-vit-base-patch32``).
        device: Device PyTorch. Auto-détecté si None.
        batch_size: Taille de batch pour l'encodage.
    """

    def __init__(
        self,
        model_name: str = Config.CLIP_MODEL_NAME,
        device: Optional[str] = None,
        batch_size: int = Config.CLIP_BATCH_SIZE,
    ):
        self.device = device or Config.DEVICE
        self.batch_size = batch_size

        logger.info("Chargement de CLIP (%s) sur %s…", model_name, self.device)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        logger.info("✅ CLIP prêt — dim embeddings : %d", Config.CLIP_EMBEDDING_DIM)

    # ── Images ────────────────────────────────────────────────────────────────

    def encode_images(
        self,
        images: Union[List[Image.Image], np.ndarray],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode une liste d'images PIL ou un tableau numpy (N, H, W, 3) en vecteurs CLIP.

        Args:
            images: Images à encoder (PIL ou numpy uint8/float32).
            normalize: Si True, normalise L2 les embeddings (requis pour la distance cosinus avec FAISS).

        Returns:
            Array float32 (N, 512).
        """
        import faiss

        # Normalisation numpy → PIL si nécessaire
        if isinstance(images, np.ndarray):
            if images.max() <= 1.0:
                images = (images * 255).astype(np.uint8)
            # Assurer 3 canaux
            if images.ndim == 3:
                images = np.stack([images] * 3, axis=-1)
            images = [Image.fromarray(img) for img in images]

        n = len(images)
        embeddings = np.zeros((n, Config.CLIP_EMBEDDING_DIM), dtype=np.float32)

        for i in range(0, n, self.batch_size):
            batch = images[i : i + self.batch_size]
            try:
                inputs = self.processor(
                    images=batch, return_tensors="pt", padding=True
                ).to(self.device)
                with torch.no_grad():
                    feats = self.model.get_image_features(**inputs)
                embeddings[i : i + len(batch)] = feats.cpu().numpy()
            except Exception as exc:
                logger.warning("⚠️ Erreur batch %d : %s", i // self.batch_size, exc)

        if normalize:
            faiss.normalize_L2(embeddings)
        return embeddings

    # ── Texte ─────────────────────────────────────────────────────────────────

    def encode_text(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """
        Encode une ou plusieurs chaînes de texte en vecteurs CLIP.

        Args:
            texts: Texte(s) à encoder.
            normalize: Normalisation L2.

        Returns:
            Array float32 (N, 512).
        """
        import faiss

        if isinstance(texts, str):
            texts = [texts]

        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs).cpu().numpy().astype(np.float32)

        if normalize:
            faiss.normalize_L2(feats)
        return feats
