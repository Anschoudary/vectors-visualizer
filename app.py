import gradio as gr
from sentence_transformers import SentenceTransformer, util
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd

# 1. Define a list of 30+ famous encoders (Hugging Face model IDs)
# Categorized for variety: General purpose, Light/Fast, Heavy/Accurate, and Multilingual
MODEL_NAMES = [
    "all-MiniLM-L6-v2", "all-mpnet-base-v2", "multi-qa-mpnet-base-dot-v1",
    "paraphrase-multilingual-MiniLM-L12-v2", "all-distilroberta-v1",
    "paraphrase-MiniLM-L3-v2", "average_word_embeddings_glove.6B.300d",
    "distiluse-base-multilingual-cased-v1", "stsb-distilbert-base",
    "klue/roberta-base", "paraphrase-albert-small-v2", "LaBSE",
    "gtr-t5-base", "sentence-t5-base", "all-MiniLM-L12-v2",
    "paraphrase-multilingual-mpnet-base-v2", "bert-base-nli-mean-tokens",
    "distilbert-base-nli-stsb-mean-tokens", "roberta-base-nli-stsb-mean-tokens",
    "facebook-dpr-ctx_encoder-multiset-base", "facebook-dpr-question_encoder-single-nq-base",
    "msmarco-distilbert-base-v4", "msmarco-roberta-base-v3",
    "average_word_embeddings_levy_dependency", "average_word_embeddings_komninos",
    "paraphrase-TinyBERT-L6-v2", "all-roberta-large-v1", "multi-qa-distilbert-cos-v1",
    "multi-qa-MiniLM-L6-cos-v1", "paraphrase-mpnet-base-v2", "bert-large-nli-max-tokens"
]

# Cache for loaded models to avoid re-loading the same model repeatedly
model_cache = {}

def create_vector_plot(v1, v2, similarity):
    """
    Plot embeddings as vectors from origin using
    first two embedding dimensions.
    """

    x1, y1 = float(v1[0]), float(v1[1])
    x2, y2 = float(v2[0]), float(v2[1])

    fig = go.Figure()

    # Vector 1
    fig.add_trace(
        go.Scatter(
            x=[0, x1],
            y=[0, y1],
            mode="lines+markers+text",
            name="Text 1",
            text=["", "Text 1"],
            textposition="top center",
            line=dict(color="blue", width=4),
            marker=dict(size=[0, 12], color="blue")
        )
    )

    # Vector 2
    fig.add_trace(
        go.Scatter(
            x=[0, x2],
            y=[0, y2],
            mode="lines+markers+text",
            name="Text 2",
            text=["", "Text 2"],
            textposition="top center",
            line=dict(color="red", width=4),
            marker=dict(size=[0, 12], color="red")
        )
    )

    # Arrow annotations
    fig.add_annotation(
        x=x1,
        y=y1,
        ax=0,
        ay=0,
        showarrow=True,
        arrowhead=3,
        arrowsize=1.5,
        arrowwidth=3,
        arrowcolor="blue"
    )

    fig.add_annotation(
        x=x2,
        y=y2,
        ax=0,
        ay=0,
        showarrow=True,
        arrowhead=3,
        arrowsize=1.5,
        arrowwidth=3,
        arrowcolor="red"
    )

    max_range = max(
        abs(x1), abs(y1),
        abs(x2), abs(y2)
    ) * 1.2

    if max_range < 1:
        max_range = 1

    fig.update_layout(
        title=f"Embedding Vectors (Similarity = {similarity:.4f})",
        template="plotly_white",
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        showlegend=True,
        width=800,
        height=600,
    )

    fig.update_xaxes(
        range=[-max_range, max_range],
        zeroline=True,
        zerolinewidth=2,
        zerolinecolor="black"
    )

    fig.update_yaxes(
        range=[-max_range, max_range],
        zeroline=True,
        zerolinewidth=2,
        zerolinecolor="black",
        scaleanchor="x",
        scaleratio=1
    )

    return fig

def process_vectors(text1, text2, model_name):

    if not text1 or not text2:
        return (
            "Please enter text in both fields.",
            "",
            "",
            None
        )

    # Load model
    if model_name not in model_cache:
        model_cache[model_name] = SentenceTransformer(model_name)

    model = model_cache[model_name]

    # Generate embeddings
    v1 = model.encode(text1)
    v2 = model.encode(text2)

    # Similarity
    similarity = util.cos_sim(v1, v2).item()
    distance = 1 - similarity

    # Full vectors
    v1_str = np.array2string(
        v1,
        precision=4,
        separator=", "
    )

    v2_str = np.array2string(
        v2,
        precision=4,
        separator=", "
    )

    # Plot
    fig = create_vector_plot(v1, v2, similarity)

    result_text = (
        f"Cosine Similarity: {similarity:.4f}\n"
        f"Cosine Distance: {distance:.4f}"
    )

    return (
        result_text,
        v1_str,
        v2_str,
        fig
    )   

# UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# Text Embedding Lab")
    gr.Markdown(
        "Compare sentence embeddings using different "
        "transformer models."
    )

    with gr.Row():

        with gr.Column():
            input_t1 = gr.Textbox(
                label="Data Input 1",
                lines=3
            )

            input_t2 = gr.Textbox(
                label="Data Input 2",
                lines=3
            )

            model_dropdown = gr.Dropdown(
                choices=MODEL_NAMES,
                value="all-MiniLM-L6-v2",
                label="Select Encoder Model"
            )

            btn = gr.Button(
                "Go -->",
                variant="primary"
            )

        with gr.Column():
            output_sim = gr.Textbox(
                label="Difference / Similarity Analysis"
            )

            plot_output = gr.Plot(
                label="Vector Visualization"
            )

    with gr.Row():

        vector_1_out = gr.Textbox(
            label="Vector 1",
            lines=10,
            interactive=False
        )

        vector_2_out = gr.Textbox(
            label="Vector 2",
            lines=10,
            interactive=False
        )

    btn.click(
        fn=process_vectors,
        inputs=[
            input_t1,
            input_t2,
            model_dropdown
        ],
        outputs=[
            output_sim,
            vector_1_out,
            vector_2_out,
            plot_output
        ]
    )

if __name__ == "__main__":
    demo.launch()