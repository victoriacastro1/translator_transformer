from pathlib import Path

import streamlit as st
import torch

import config
from evaluate_basic import beam_search_translate, greedy_translate, load_trained_model
from src.vocab import load_vocab


@st.cache_resource
def load_translator():
    device = torch.device(config.DEVICE)
    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    checkpoint_path = checkpoint_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No se encontro el checkpoint: {checkpoint_path}")

    src_vocab = load_vocab(checkpoint_dir / "src_vocab.json")
    tgt_vocab = load_vocab(checkpoint_dir / "tgt_vocab.json")
    model = load_trained_model(checkpoint_path, src_vocab, tgt_vocab, device)
    return model, src_vocab, tgt_vocab, device


def translate_text(model, src_vocab, tgt_vocab, device, text, decoding, beam_size):
    if decoding == "Beam search":
        return beam_search_translate(
            model,
            text,
            src_vocab,
            tgt_vocab,
            device,
            max_length=config.MAX_LENGTH,
            beam_size=beam_size,
        )

    return greedy_translate(
        model,
        text,
        src_vocab,
        tgt_vocab,
        device,
        max_length=config.MAX_LENGTH,
    )


def main():
    st.set_page_config(page_title="Traductor EN -> ES")

    st.title("Traductor inglés -> español")
    st.write("Demo")

    try:
        model, src_vocab, tgt_vocab, device = load_translator()
    except FileNotFoundError as error:
        st.error(str(error))
        st.info("Entrena el modelo primero con: python train.py")
        return

    text = st.text_area(
        "Texto en ingles",
        value="I like books.",
        height=120,
    )

    decoding = st.selectbox("Metodo de decodificacion", ["Beam search", "Greedy"])
    beam_size = st.slider("Beam size", min_value=1, max_value=10, value=5)

    if st.button("Traducir"):
        if not text.strip():
            st.warning("Escribe una frase en ingles.")
            return

        with st.spinner("Traduciendo..."):
            translation = translate_text(
                model,
                src_vocab,
                tgt_vocab,
                device,
                text,
                decoding,
                beam_size,
            )

        st.subheader("Traduccion")
        st.success(translation)

    st.caption(f"Checkpoint: {config.CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
