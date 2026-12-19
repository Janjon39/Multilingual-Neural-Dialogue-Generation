"""Interactive demo of the three dialogue models (bonus 5.1 and the live demo).

Run from the project root:
    .venv\\Scripts\\python app\\app.py
then open http://127.0.0.1:7860

Tabs
  Chat     - talk to one model; the last 3 turns are used as context, exactly as in training
  Compare  - send one message to all three models and see the replies side by side
  About    - what each model is, and the evaluation results
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from dialogue.inference import MAX_HISTORY, MODELS, ModelHub  # noqa: E402

hub = ModelHub()
LABEL_TO_KEY = {v: k for k, v in MODELS.items()}
STRATEGY_LABELS = {
    "Beam search (k=5)": "beam5",
    "Greedy": "greedy",
    "Nucleus sampling (p=0.9, T=0.8)": "nucleus",
}
LANG_NAME = {"en": "English", "ar": "Arabic", "other": "?"}
EXAMPLES = [
    "I finally passed my driving test after three tries!",
    "My best friend is moving to another country next month.",
    "I forgot my mother's birthday yesterday and I feel terrible.",
    "نجحت في امتحاني اليوم! أنا سعيد جدا",
    "خسرت وظيفتي اليوم وأنا قلق جدا بشأن المستقبل",
    "كلبي مريض منذ أسبوع ولا أعرف ماذا أفعل",
]

# Text direction follows each paragraph's first strong character, so Arabic renders right-to-left
# and English left-to-right inside the same chat.
CSS = """
.message p, .message, textarea, .reply-box textarea { unicode-bidi: plaintext; text-align: start; }
footer { display: none !important; }
"""


def _turns(chat_messages):
    """Flatten the Chatbot's message list into plain turns (user, bot, user, ...)."""
    return [m["content"] for m in chat_messages if isinstance(m.get("content"), str)]


def chat_respond(message, chat, model_label, strategy_label):
    message = (message or "").strip()
    if not message:
        return "", chat, gr.update()
    history = _turns(chat) + [message]
    out = hub.reply(LABEL_TO_KEY[model_label], history, STRATEGY_LABELS[strategy_label])
    chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": out["reply"]}]
    used = history[-MAX_HISTORY:]
    info = (f"**{model_label}** · {strategy_label} · {out['seconds']:.2f}s · "
            f"input: {LANG_NAME[out['input_lang']]} → reply: {LANG_NAME[out['reply_lang']]}\n\n"
            f"Context sent to the model ({len(used)} turn{'s' if len(used) > 1 else ''}): "
            + " **|** ".join(used))
    return "", chat, info


def compare(message, previous, strategy_label):
    message = (message or "").strip()
    if not message:
        return ["", "", ""] + [""]
    history = [t for t in (previous or "").split("\n") if t.strip()] + [message]
    outs, rows = [], []
    for key, label in MODELS.items():
        r = hub.reply(key, history, STRATEGY_LABELS[strategy_label])
        outs.append(r["reply"])
        rows.append(f"| {label} | {r['seconds']:.2f}s | {LANG_NAME[r['reply_lang']]} |")
    table = "| Model | Time | Reply language |\n|---|---|---|\n" + "\n".join(rows)
    return outs + [table]


def results_table():
    gen = ROOT / "outputs" / "generations"
    frames = [pd.read_csv(gen / f"{m}__metrics.csv") for m in MODELS if (gen / f"{m}__metrics.csv").exists()]
    if not frames:
        return "Run notebooks 03-05 to produce the evaluation results."
    df = pd.concat(frames)
    df = df[(df.strategy == "beam5") & (df.lang == "all")]
    df["model"] = df["model"].map(MODELS)
    df = df[["model", "bleu", "chrf", "semantic_sim", "context_sim", "distinct_2", "same_language"]].round(3)
    header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return header + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)


with gr.Blocks(title="Empathetic dialogue demo (EN/AR)", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Multilingual empathetic dialogue · English + Arabic\n"
                "Tell the bot about something that happened to you, in **English or Arabic**. "
                "It replies in the same language. Three models trained in this project are available.")
    with gr.Tab("Chat"):
        with gr.Row():
            model_dd = gr.Dropdown(list(MODELS.values()), value=MODELS["mt5"], label="Model")
            strat_dd = gr.Dropdown(list(STRATEGY_LABELS), value="Beam search (k=5)", label="Decoding strategy")
        chatbot = gr.Chatbot(type="messages", height=420, label="Conversation", allow_tags=False)
        msg = gr.Textbox(placeholder="Type a message in English or Arabic and press Enter…", label="Your message")
        info = gr.Markdown()
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("New conversation")
        gr.Examples(EXAMPLES, inputs=msg)
        send.click(chat_respond, [msg, chatbot, model_dd, strat_dd], [msg, chatbot, info])
        msg.submit(chat_respond, [msg, chatbot, model_dd, strat_dd], [msg, chatbot, info])
        clear.click(lambda: ([], "", ""), None, [chatbot, msg, info])

    with gr.Tab("Compare models"):
        gr.Markdown("Send the **same** message to all three models.")
        c_msg = gr.Textbox(label="Message", placeholder="e.g. I got promoted at work today!")
        c_prev = gr.Textbox(label="Optional earlier turns (one per line, oldest first)", lines=2)
        c_strat = gr.Dropdown(list(STRATEGY_LABELS), value="Beam search (k=5)", label="Decoding strategy")
        c_btn = gr.Button("Generate with all models", variant="primary")
        with gr.Row():
            c_out = [gr.Textbox(label=label, lines=3, elem_classes="reply-box") for label in MODELS.values()]
        c_table = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=c_msg)
        c_btn.click(compare, [c_msg, c_prev, c_strat], c_out + [c_table])
        c_msg.submit(compare, [c_msg, c_prev, c_strat], c_out + [c_table])

    with gr.Tab("About"):
        gr.Markdown(f"""
### The models
| | Architecture | Size | Trained |
|---|---|---|---|
| **GRU seq2seq** | bidirectional GRU encoder, GRU decoder, Bahdanau attention | 6.3M | from scratch |
| **Transformer** | encoder-decoder written from scratch in PyTorch | 30.3M | from scratch |
| **mT5-small** | pretrained multilingual Transformer (Google) | 300M | fine-tuned |

Data: EmpatheticDialogues (English) and its Arabic translation (Naous et al., 2020).
The bot plays the *listener*; it sees the last {MAX_HISTORY} turns of the conversation.

### Decoding strategies
- **Beam search**: keeps the 5 best partial replies; most relevant, most generic.
- **Greedy**: the single most likely word each step; fast.
- **Nucleus sampling**: random among the words that make up 90% of the probability; most varied.

### Test results (beam search, 1,000 English + 1,000 Arabic inputs)
{results_table()}

*semantic_sim* = meaning similarity to the human reply, *context_sim* = similarity to the user's message,
*distinct_2* = variety of word pairs. Details: notebook 06 and the report.

**Limitations:** trained on machine-translated Modern Standard Arabic (no dialects), short conversations,
and replies are often generic. This is a course project, not a support service.
""")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
