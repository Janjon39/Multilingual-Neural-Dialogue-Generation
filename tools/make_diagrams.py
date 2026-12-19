"""Draw the three model-architecture diagrams used in the report and the slides.

Output: outputs/figures/arch_gru.png, arch_transformer.png, arch_mt5.png
Usage:  .venv\\Scripts\\python tools\\make_diagrams.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"
C = {"enc": "#DCE8F5", "dec": "#FBE3D2", "att": "#E3F1DF", "io": "#F2F2F2", "edge": "#4A4A4A",
     "pre": "#EDE4F5"}


def box(ax, x, y, w, h, text, color, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=C["edge"], lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, lw=1.2,
                                 color=color or C["edge"], linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def gru():
    fig, ax = canvas(13, 5.6)
    ax.text(6.5, 5.3, "Model 1 · GRU encoder-decoder with Bahdanau attention", ha="center", fontsize=13, weight="bold")
    xs = [1.0, 2.2, 3.4, 4.6]
    for x, t in zip(xs, ["x₁", "x₂", "…", "x_S"]):
        box(ax, x, 0.6, 0.9, 0.5, t, C["io"])
        box(ax, x, 1.6, 0.9, 0.5, "Emb", C["enc"], 9)
        box(ax, x, 2.7, 0.95, 0.75, "BiGRU\n→ ←", C["enc"], 9)
        arrow(ax, x, 0.85, x, 1.35); arrow(ax, x, 1.85, x, 2.32)
    for a_, b_ in zip(xs, xs[1:]):
        arrow(ax, a_ + 0.48, 2.85, b_ - 0.48, 2.85); arrow(ax, b_ - 0.48, 2.55, a_ + 0.48, 2.55)
    ax.text(2.8, 3.3, "memory h₁ … h_S (one vector per history token)", ha="center", fontsize=9, style="italic")
    ax.text(2.8, 0.1, "ENCODER: dialogue history (t₁ <sep> t₂ <sep> t₃)", ha="center", fontsize=10, weight="bold")
    box(ax, 6.7, 4.35, 3.7, 0.95, "Bahdanau attention (query = decoder state s_t)\n"
        "α_tj = softmax_j( vᵀ tanh(W_s s_t + W_h h_j) )\nc_t = Σ_j α_tj h_j", C["att"], 8.5)
    arrow(ax, 3.4, 3.5, 4.82, 4.35, rad=-0.15)
    box(ax, 6.7, 2.0, 1.1, 0.5, "bridge", C["enc"], 9)
    arrow(ax, 5.07, 2.7, 6.15, 2.1)
    dx = [9.2, 10.6, 12.0]
    for x, i, o in zip(dx, ["<s>", "y₁", "y₂"], ["y₁", "y₂", "</s>"]):
        box(ax, x, 0.6, 0.9, 0.5, i, C["io"])
        box(ax, x, 1.6, 0.9, 0.5, "Emb", C["dec"], 9)
        box(ax, x, 2.7, 0.95, 0.75, "GRU", C["dec"], 10)
        box(ax, x, 3.9, 0.9, 0.5, "softmax", C["dec"], 8.5)
        box(ax, x, 4.8, 0.7, 0.45, o, C["io"])
        arrow(ax, x, 0.85, x, 1.35); arrow(ax, x, 1.85, x, 2.32); arrow(ax, x, 3.08, x, 3.65); arrow(ax, x, 4.15, x, 4.57)
    for a_, b_ in zip(dx, dx[1:]):
        arrow(ax, a_ + 0.48, 2.7, b_ - 0.48, 2.7)
    arrow(ax, 7.25, 2.0, 8.72, 2.55)
    arrow(ax, 8.55, 4.1, 8.75, 3.0, ls="--", color="#2E7D32", rad=-0.2)
    ax.text(8.15, 3.35, "c_t", fontsize=10, color="#2E7D32", weight="bold")
    ax.text(10.6, 0.1, "DECODER: reply, one token at a time", ha="center", fontsize=10, weight="bold")
    ax.text(10.6, -0.25, "(training: gold previous token = teacher forcing)", ha="center", fontsize=8, style="italic")
    fig.savefig(OUT / "arch_gru.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def transformer():
    fig, ax = canvas(11, 7.2)
    ax.text(5.5, 6.95, "Model 2 · Transformer encoder-decoder (from scratch, Pre-LN)", ha="center", fontsize=13, weight="bold")
    # encoder column
    ex = 2.6
    box(ax, ex, 0.45, 3.2, 0.5, "history tokens", C["io"])
    box(ax, ex, 1.3, 3.2, 0.6, "Embedding·√d + positional encoding", C["enc"], 9)
    box(ax, ex, 3.25, 3.6, 2.4, "", "#F7FAFD")
    box(ax, ex, 2.6, 3.0, 0.6, "LayerNorm → multi-head\nSELF-attention (+ residual)", C["enc"], 8.5)
    box(ax, ex, 3.75, 3.0, 0.6, "LayerNorm → feed-forward\n(+ residual)", C["enc"], 8.5)
    ax.text(ex + 1.95, 3.25, "× N", fontsize=11, weight="bold")
    box(ax, ex, 5.0, 3.2, 0.5, "final LayerNorm → memory", C["enc"], 9)
    for y1, y2 in [(0.7, 1.0), (1.6, 2.3), (2.9, 3.45), (4.05, 4.75)]:
        arrow(ax, ex, y1, ex, y2)
    ax.text(ex, 5.55, "padding mask: never attend to <pad>", ha="center", fontsize=8.5, style="italic")
    # decoder column
    dx = 8.0
    box(ax, dx, 0.45, 3.2, 0.5, "reply so far (shifted right)", C["io"])
    box(ax, dx, 1.3, 3.2, 0.6, "Embedding·√d + positional encoding", C["dec"], 9)
    box(ax, dx, 3.35, 3.6, 3.0, "", "#FDF8F4")
    box(ax, dx, 2.35, 3.0, 0.6, "LayerNorm → MASKED multi-head\nself-attention (+ residual)", C["dec"], 8.5)
    box(ax, dx, 3.35, 3.0, 0.6, "LayerNorm → CROSS-attention\nQ = reply, K,V = memory", C["att"], 8.5)
    box(ax, dx, 4.35, 3.0, 0.6, "LayerNorm → feed-forward\n(+ residual)", C["dec"], 8.5)
    ax.text(dx + 1.95, 3.35, "× N", fontsize=11, weight="bold")
    box(ax, dx, 5.45, 3.2, 0.55, "LayerNorm → · Eᵀ (tied) → softmax", C["dec"], 9)
    box(ax, dx, 6.3, 1.8, 0.45, "next token", C["io"])
    for y1, y2 in [(0.7, 1.0), (1.6, 2.05), (2.65, 3.05), (3.65, 4.05), (4.65, 5.17), (5.73, 6.07)]:
        arrow(ax, dx, y1, dx, y2)
    arrow(ax, ex + 1.6, 5.0, dx - 1.5, 3.45, rad=-0.15, color="#2E7D32")
    ax.text(5.3, 4.65, "memory", fontsize=9, color="#2E7D32")
    ax.text(dx, 0.0, "causal mask: position t sees only ≤ t", ha="center", fontsize=8.5, style="italic")
    ax.text(5.3, 6.55, "one embedding matrix E shared by encoder, decoder and output", ha="center", fontsize=8.5,
            style="italic")
    fig.savefig(OUT / "arch_transformer.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def mt5():
    fig, ax = canvas(12, 3.6)
    ax.text(6, 3.35, "Model 3 · fine-tuning pretrained mT5-small", ha="center", fontsize=13, weight="bold")
    box(ax, 1.4, 1.6, 2.3, 1.3, "mC4 corpus\n101 languages\n(span corruption\npretraining, by Google)", C["pre"], 9)
    box(ax, 4.3, 1.6, 2.3, 1.3, "mT5-small\n8+8 layers, d=512\n300M params\n250k vocab", C["pre"], 9.5, True)
    box(ax, 7.3, 1.6, 2.5, 1.3, "our data (EN + AR)\n\"turn₁ | turn₂ | turn₃\"\n→ \"reply\"", C["io"], 9)
    box(ax, 10.4, 1.6, 2.3, 1.3, "fine-tuned mT5\nall weights updated\nAdafactor, lr 1e-3\n5 epochs", C["att"], 9)
    arrow(ax, 2.57, 1.6, 3.13, 1.6); arrow(ax, 5.47, 1.6, 6.03, 1.6); arrow(ax, 8.57, 1.6, 9.23, 1.6)
    ax.text(2.85, 2.35, "pretrained", fontsize=8, ha="center", style="italic")
    ax.text(5.75, 2.35, "load + own\ntokenizer", fontsize=8, ha="center", style="italic")
    ax.text(8.9, 2.35, "fine-tune", fontsize=8, ha="center", style="italic")
    ax.text(6, 0.35, "before fine-tuning it only outputs sentinels: \"<extra_id_0>\"; "
            "after: \"I'm sorry to hear that. What happened?\"", ha="center", fontsize=9, style="italic")
    fig.savefig(OUT / "arch_mt5.png", dpi=160, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    gru(); transformer(); mt5()
    print("saved to", OUT)
