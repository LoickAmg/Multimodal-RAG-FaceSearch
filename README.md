# 🧠 Multimodal RAG & Face Search

Moteur de recherche multimodal basé sur **CLIP** (OpenAI), **FAISS** (Meta) et **LM Studio** (LLM local). Deux moteurs distincts partageant la même infrastructure :

| Moteur | Source | Dataset | Requête |
|---|---|---|---|
| **FaceSearchEngine** | TP1 | LFW (Labeled Faces in the Wild) | Image → Top-K visages + réponse LLM |
| **ImageSearchEngine** | TP2 | ImageNet-mini (Kaggle) | Texte → Images · Image → Images similaires |

---

## 📁 Structure

```
Multimodal-RAG-FaceSearch/
├── src/
│   ├── config.py          # Toute la config — secrets via .env
│   ├── embedder.py        # Encodeur CLIP partagé (images + textes)
│   ├── faiss_index.py     # Wrapper FAISS (build, search, save, load)
│   ├── face_search.py     # TP1 — LFW + CLIP + FAISS + LM Studio RAG
│   ├── image_search.py    # TP2 — ImageNet-mini + CLIP + FAISS
│   └── utils.py
├── notebooks/             # TPs originaux (référence)
├── data/                  # Cache embeddings + index (non versionné)
├── app.py                 # Interface Gradio unifiée
├── .env.example           # Template de configuration
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_USERNAME/Multimodal-RAG-FaceSearch.git
cd Multimodal-RAG-FaceSearch
pip install -r requirements.txt

# Configuration des secrets
cp .env.example .env
# Éditer .env avec tes credentials Kaggle + URL LM Studio
```

---

## 🚀 Usage

```bash
# Interface Gradio complète (FaceSearch + ImageSearch)
python app.py

# FaceSearch en ligne de commande
python -m src.face_search --image mon_visage.jpg --top-k 5
python -m src.face_search --image mon_visage.jpg --no-llm   # Sans LM Studio

# ImageSearch en ligne de commande
python -m src.image_search --query "a golden retriever"
python -m src.image_search --image requete.jpg
```

---

## 🔐 Sécurité — Credentials Kaggle

Les notebooks originaux contenaient les credentials en dur dans le code. Ce projet les déplace dans un fichier `.env` (jamais commité) :

```
KAGGLE_USERNAME=ton_username
KAGGLE_KEY=ta_clé_api
```

Le `.gitignore` exclut `.env`, les embeddings (`.npy`, `.pkl`, `.bin`) et le dossier `data/`.

---

## 🏗️ Architecture

```
Image/Texte requête
       │
       ▼
  CLIPEmbedder           (embedder.py)
  ── vecteur 512D ──
       │
       ▼
   FaissIndex            (faiss_index.py)
  ── top-K résultats ──
       │
       ▼
  LM Studio (optionnel)  (face_search.py)
  ── réponse enrichie ──
```

FAISS utilise un index `IndexFlatIP` (produit scalaire = cosine similarity sur vecteurs L2-normalisés). Le premier démarrage encode l'ensemble du dataset et sauvegarde le cache dans `data/cache/` — les démarrages suivants chargent directement depuis le cache.

---

## 🔗 Liens

- Part of the **ARK-Brain** ecosystem
- [CLIP (OpenAI)](https://openai.com/research/clip) · [FAISS (Meta)](https://github.com/facebookresearch/faiss)
