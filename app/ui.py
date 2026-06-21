"""
Modern Gradio chat UI for the RAG Apicultura assistant.

A beekeeper-themed interface (honey orange/yellow, blue accents, black text)
with a two-panel layout: a control panel to ingest a PDF or YouTube video, and
a chat panel to ask questions about the loaded content (with conversation
memory and per-source filtering).

Run with:
    python -m app.ui
"""

import re

import gradio as gr

from app.ingest import (
    ingest_default_folders,
    ingest_documents,
    ingest_youtube_video,
)
from app.query import inference
from app.utils import friendly_error

# --------------------------------------------------------------------------- #
# Beekeeper palette
# --------------------------------------------------------------------------- #
HONEY_ORANGE = "#F59E0B"
HONEY_YELLOW = "#FBBF24"
BEE_BLUE = "#2563EB"
BEE_BLUE_DARK = "#1E40AF"
BEE_BLACK = "#171717"

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.amber,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#FFFCF5",
    body_text_color=BEE_BLACK,
    block_background_fill="#FFFFFF",
    block_border_width="0px",
    block_label_text_color=BEE_BLACK,
    block_title_text_color=BEE_BLACK,
    button_large_radius="12px",
    button_small_radius="10px",
    input_radius="12px",
    button_primary_background_fill=f"linear-gradient(92deg, {HONEY_ORANGE}, {HONEY_YELLOW})",
    button_primary_background_fill_hover=f"linear-gradient(92deg, {HONEY_YELLOW}, {HONEY_ORANGE})",
    button_primary_text_color=BEE_BLACK,
    button_primary_border_color=HONEY_ORANGE,
    button_secondary_background_fill=BEE_BLUE,
    button_secondary_background_fill_hover=BEE_BLUE_DARK,
    button_secondary_text_color="#FFFFFF",
    button_secondary_border_color=BEE_BLUE,
    input_background_fill="#FFFDF7",
    input_border_color="#F1E3C0",
    input_border_color_focus=HONEY_ORANGE,
)

# Honeycomb pattern (SVG data URI) used as a subtle header overlay.
_HONEYCOMB = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='56' height='100' viewBox='0 0 56 100'%3E%3Cpath d='M28 66L0 50L0 "
    "16L28 0L56 16L56 50L28 66L28 100' fill='none' stroke='%23ffffff' "
    "stroke-opacity='0.18' stroke-width='2'/%3E%3C/svg%3E\")"
)

CSS = f"""
.gradio-container {{max-width: 1180px !important; margin: 0 auto !important;}}

/* ---- Header ---- */
#hero {{
    position: relative;
    text-align: center;
    background: linear-gradient(135deg, {HONEY_ORANGE} 0%, {HONEY_YELLOW} 100%),
                {_HONEYCOMB};
    background-blend-mode: overlay;
    border-radius: 22px;
    padding: 34px 34px;
    margin-bottom: 18px;
    box-shadow: 0 12px 30px rgba(245,158,11,0.28);
    overflow: hidden;
}}
#hero h1 {{
    margin: 0; font-size: 2.2rem; font-weight: 800; color: {BEE_BLACK};
    letter-spacing: -0.5px;
}}
#hero p {{
    margin: 10px auto 0 auto; font-size: 1.05rem; color: {BEE_BLACK};
    opacity: 0.82; max-width: 620px;
}}
#hero .pills {{
    margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap;
    justify-content: center;
}}
#hero .pill {{
    background: rgba(23,23,23,0.88); color: #fff; font-size: 0.78rem;
    font-weight: 600; padding: 5px 12px; border-radius: 999px;
}}

/* ---- Cards ---- */
.bee-card {{
    background: #fff;
    border: 1px solid #F1E3C0;
    border-radius: 18px !important;
    padding: 18px 18px 20px 18px !important;
    box-shadow: 0 6px 22px rgba(23,23,23,0.06);
}}
.bee-card h3 {{
    margin: 0 0 4px 0; font-size: 1.05rem; font-weight: 700; color: {BEE_BLACK};
}}
.bee-card .hint {{font-size: 0.85rem; color: #8A7B57; margin-bottom: 10px;}}

/* ---- Status chip ---- */
#source-chip .chip {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 14px; border-radius: 999px; font-weight: 600; font-size: 0.9rem;
    border: 1px solid #eee;
}}
.chip.empty {{background: #F5F5F4; color: #78716C;}}
.chip.loaded {{background: #ECFDF5; color: #047857; border-color: #A7F3D0;}}
.chip .dot {{width: 9px; height: 9px; border-radius: 50%;}}
.chip.empty .dot {{background: #A8A29E;}}
.chip.loaded .dot {{background: #10B981; box-shadow: 0 0 0 4px rgba(16,185,129,0.18);}}

/* ---- Section accent ---- */
.section-title {{
    display: flex; align-items: center; gap: 10px;
    font-weight: 700; font-size: 1.15rem; color: {BEE_BLACK}; margin: 4px 0 2px 2px;
}}
.section-title .bar {{width: 6px; height: 22px; border-radius: 6px; background: {BEE_BLUE};}}

/* ---- Suggested-question example prompts (ChatInterface) ---- */
.examples button, .example {{
    border: 1px solid {HONEY_YELLOW} !important;
    background: #FFF7E6 !important;
    color: {BEE_BLACK} !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease;
}}
.examples button:hover, .example:hover {{
    background: linear-gradient(92deg, {HONEY_ORANGE}, {HONEY_YELLOW}) !important;
    border-color: {HONEY_ORANGE} !important;
    transform: translateY(-1px);
}}

footer {{visibility: hidden;}}
"""

HEADER_HTML = """
<div id="hero">
    <h1>🐝 Assistente do Apicultor</h1>
    <p>Carregue documentos ou vídeos sobre apicultura e converse com o seu
       assistente inteligente.</p>
    <div class="pills">
        <span class="pill">📄 PDF</span>
        <span class="pill">🎥 YouTube</span>
        <span class="pill">🧠 Memória de conversa</span>
        <span class="pill">🍯 Maneio · Sanidade apícola · Mel</span>
    </div>
</div>
"""


TIER_STANDARD = "👤 Standard"
TIER_PREMIUM = "⭐ Premium"

SUGGESTED_QUESTIONS = [
    "📋 Faz um resumo do conteúdo.",
    "🪲 Como prevenir e tratar a varroose?",
    "🍯 Qual a melhor época para a colheita do mel?",
    "🐝 Como reconhecer uma colmeia saudável?",
    "🌸 Que cuidados ter na alimentação das abelhas?",
    "🚪 Como evitar a enxameação?",
]


def _level(tier: str) -> str:
    """Map a UI tier label to a Chroma access_level."""
    return "premium" if tier and tier.startswith("⭐") else "public"


def _tier_badge(tier: str) -> str:
    if _level(tier) == "premium":
        return (
            '<div id="source-chip"><span class="chip loaded"><span class="dot"></span>'
            "⭐ Premium · acesso a conteúdo público + premium</span></div>"
        )
    return (
        '<div id="source-chip"><span class="chip empty"><span class="dot"></span>'
        "👤 Standard · acesso apenas a conteúdo público</span></div>"
    )


def reingest_library() -> str:
    """Re-ingest data/public (public) and data/premium (premium)."""
    try:
        summary = ingest_default_folders()
    except Exception as exc:  # noqa: BLE001
        return f"❌ Erro ao ingerir a biblioteca: {exc}"

    def _fmt(items: list[dict]) -> str:
        if not items:
            return "—"
        return ", ".join(f"{it['name']} (🏷️{it['topic']}, {it['chunks']})" for it in items)

    pub, prem = summary["public"], summary["premium"]
    return (
        f"✅ Biblioteca ingerida.\n"
        f"📂 Público ({len(pub)}): {_fmt(pub)}\n"
        f"⭐ Premium ({len(prem)}): {_fmt(prem)}"
    )


def load_pdf(path_or_url: str, tier: str) -> str:
    if not path_or_url.strip():
        return "⚠️ Indique o caminho ou URL de um PDF."
    level = _level(tier)
    try:
        chunks, topic = ingest_documents(path_or_url.strip(), level)
        return f"✅ PDF carregado [{level}] · 🏷️ {topic} · 🧩 {chunks} blocos"
    except Exception as exc:  # noqa: BLE001
        return friendly_error(exc)


def load_video(url_or_id: str, tier: str) -> str:
    if not url_or_id.strip():
        return "⚠️ Cole o URL ou o ID de um vídeo do YouTube."
    level = _level(tier)
    try:
        chunks, topic, video_id = ingest_youtube_video(url_or_id.strip(), level)
        return f"✅ Vídeo carregado [{level}] · 🏷️ {topic} · 🧩 {chunks} blocos"
    except Exception as exc:  # noqa: BLE001
        return friendly_error(exc)


def chat_fn(message: str, history: list, tier: str) -> str:
    """ChatInterface callback. Answers within the user's access level."""
    # Drop any leading emoji/symbols (from the suggestion chips) before retrieval.
    clean = re.sub(r"^[^\wÀ-ÿ]+", "", (message or "").strip())
    if not clean:
        return "🐝 Escreva uma pergunta sobre apicultura."
    try:
        return inference(clean, access_level=_level(tier), chat_history=history or [])
    except Exception as exc:  # noqa: BLE001
        return friendly_error(exc)


def resolve_tier(name: str | None) -> str:
    """Map a CLI/string tier name ('premium'/'standard') to a tier label."""
    return TIER_PREMIUM if (name or "").strip().lower().startswith("prem") else TIER_STANDARD


def build_demo(default_tier: str = TIER_STANDARD) -> gr.Blocks:
    with gr.Blocks(title="Assistente do Apicultor") as demo:
        gr.HTML(HEADER_HTML)

        # ---- Control card: access level + library ----
        with gr.Group(elem_classes="bee-card"):
            gr.HTML(
                '<div class="section-title"><span class="bar"></span>'
                "1 · Nível de acesso e biblioteca</div>"
            )
            with gr.Row(equal_height=True):
                # Only the launched tier's box is shown, so a user cannot
                # self-promote to a level they don't have.
                tier = gr.Radio(
                    choices=[default_tier],
                    value=default_tier,
                    label="Perfil de acesso",
                    info="Standard vê só conteúdo público; Premium vê público + premium.",
                    scale=2,
                )
                tier_badge = gr.HTML(_tier_badge(default_tier))

            with gr.Accordion("📥 Adicionar conteúdo à biblioteca", open=False):
                gr.Markdown(
                    "Os ficheiros de `data/public` (público) e `data/premium` (premium) "
                    "são ingeridos automaticamente ao iniciar a app. Aqui pode "
                    "reingerir ou acrescentar conteúdo no nível selecionado acima."
                )
                reingest_button = gr.Button("🔄 Reingerir biblioteca (público + premium)")
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, min_width=240):
                        pdf_input = gr.Textbox(
                            label="📄 PDF (caminho local ou URL)",
                            placeholder="data/public/maneio.pdf  ou  https://.../doc.pdf",
                        )
                        pdf_button = gr.Button("Carregar PDF 🍯", variant="primary")
                    with gr.Column(scale=1, min_width=240):
                        video_input = gr.Textbox(
                            label="🎥 Vídeo do YouTube (URL ou ID)",
                            placeholder="https://www.youtube.com/watch?v=...",
                        )
                        video_button = gr.Button("Carregar vídeo 🎬", variant="secondary")
                ingest_output = gr.Textbox(
                    label="Estado", interactive=False, lines=3
                )

        # ---- Chat card: full width ----
        with gr.Group(elem_classes="bee-card"):
            gr.HTML(
                '<div class="section-title"><span class="bar"></span>'
                "2 · Conversar com o assistente</div>"
            )
            gr.ChatInterface(
                fn=chat_fn,
                additional_inputs=[tier],
                chatbot=gr.Chatbot(
                    height=480,
                    show_label=False,
                    placeholder="🍯 <b>Pronto para ajudar.</b><br>Escolha uma "
                    "pergunta sugerida ou escreva a sua dúvida sobre apicultura.",
                ),
                textbox=gr.Textbox(
                    show_label=False,
                    placeholder="Escreva a sua pergunta sobre apicultura...",
                    autofocus=True,
                ),
                # With additional_inputs, examples must be lists; the tier uses
                # its current value, so each example only sets the message.
                examples=[[q] for q in SUGGESTED_QUESTIONS],
                run_examples_on_click=True,
                fill_height=False,
            )

        # ---- Wiring ----
        tier.change(_tier_badge, inputs=tier, outputs=tier_badge)
        reingest_button.click(reingest_library, outputs=ingest_output)
        pdf_button.click(load_pdf, inputs=[pdf_input, tier], outputs=ingest_output)
        video_button.click(load_video, inputs=[video_input, tier], outputs=ingest_output)

    return demo


if __name__ == "__main__":
    import sys

    # Optional CLI tier: `python -m app.ui premium`  (default: standard)
    default_tier = resolve_tier(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Starting UI with access tier: {default_tier}")

    # Auto-ingest the default library (data/public=public, data/premium=premium).
    ingest_default_folders()
    # Gradio 6 takes theme/css at launch time, not on the Blocks constructor.
    build_demo(default_tier).launch(theme=THEME, css=CSS, debug=True)
