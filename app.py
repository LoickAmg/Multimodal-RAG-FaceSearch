"""
app.py — Interface Gradio pour FaceSearch (TP1) et ImageSearch (TP2).

Usage :
    python app.py                    # Lance sur http://localhost:7860
    python app.py --share            # Tunnel public Gradio
    python app.py --mode face        # Seulement la reconnaissance faciale
    python app.py --mode image       # Seulement la recherche d'images
"""
import argparse
import logging
from typing import List, Optional

from src.utils import get_logger

logger = get_logger(__name__)


def build_face_tab():
    """Tab Gradio pour la reconnaissance faciale (TP1)."""
    import gradio as gr
    from src.face_search import FaceSearchEngine

    engine = FaceSearchEngine()

    def run_face_search(img, top_k, use_llm):
        from PIL import Image
        if img is None:
            return "Aucune image fournie.", []
        pil_img = Image.fromarray(img).convert("RGB")
        if use_llm:
            text_result = engine.query_with_llm(pil_img, top_k=top_k)
        else:
            results = engine.search(pil_img, top_k=top_k)
            text_result = "\n".join(
                f"{i+1}. {r['name']} — score : {r['score']:.4f}"
                for i, r in enumerate(results)
            )
        return text_result

    with gr.Tab("🔍 Reconnaissance Faciale (TP1)"):
        gr.Markdown("### CLIP + FAISS + LM Studio — Identification sur LFW")
        with gr.Row():
            img_input = gr.Image(label="Image requête", type="numpy")
            with gr.Column():
                top_k_slider = gr.Slider(1, 20, value=5, step=1, label="Top K")
                use_llm_cb   = gr.Checkbox(value=True, label="Enrichir avec LM Studio")
                btn          = gr.Button("Rechercher", variant="primary")
        output_text = gr.Textbox(label="Résultats", lines=10)
        btn.click(run_face_search, inputs=[img_input, top_k_slider, use_llm_cb], outputs=output_text)


def build_image_tab():
    """Tab Gradio pour la recherche d'images (TP2)."""
    import gradio as gr
    from src.image_search import ImageSearchEngine
    from PIL import Image as PILImage
    import os

    engine = ImageSearchEngine()

    def run_text_search(query, top_k):
        if not query.strip():
            return []
        results = engine.search_by_text(query, top_k=top_k)
        gallery = []
        for r in results:
            try:
                gallery.append((PILImage.open(r["path"]).convert("RGB"), r["class"]))
            except Exception:
                pass
        return gallery

    def run_image_search(img, top_k):
        if img is None:
            return []
        pil_img = PILImage.fromarray(img).convert("RGB")
        results = engine.search_by_image(pil_img, top_k=top_k)
        gallery = []
        for r in results:
            try:
                gallery.append((PILImage.open(r["path"]).convert("RGB"), r["class"]))
            except Exception:
                pass
        return gallery

    with gr.Tab("🖼️ Recherche d'Images (TP2)"):
        gr.Markdown("### CLIP + FAISS — Text-to-Image & Image-to-Image sur ImageNet-mini")
        top_k_slider = gr.Slider(1, 20, value=10, step=1, label="Top K")

        with gr.Tab("Texte → Images"):
            text_input = gr.Textbox(label="Requête texte", placeholder="a golden retriever in a park")
            text_btn   = gr.Button("Rechercher", variant="primary")
            gallery_t  = gr.Gallery(label="Résultats", columns=5)
            text_btn.click(run_text_search, inputs=[text_input, top_k_slider], outputs=gallery_t)

        with gr.Tab("Image → Images similaires"):
            img_input2 = gr.Image(label="Image requête", type="numpy")
            img_btn    = gr.Button("Rechercher", variant="primary")
            gallery_i  = gr.Gallery(label="Résultats", columns=5)
            img_btn.click(run_image_search, inputs=[img_input2, top_k_slider], outputs=gallery_i)


def main():
    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["face", "image", "all"], default="all")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    with gr.Blocks(title="Multimodal RAG & FaceSearch") as demo:
        gr.Markdown("# 🧠 Multimodal RAG & Face Search\nCLIP · FAISS · LM Studio")

        if args.mode in ("face", "all"):
            build_face_tab()
        if args.mode in ("image", "all"):
            build_image_tab()

    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
