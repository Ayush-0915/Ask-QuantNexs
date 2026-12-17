import html
import re
from pathlib import Path

import streamlit as st

from config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from src.llm import label as llm_label

st.set_page_config(page_title="Ask QuantNexs", page_icon=":speech_balloon:", layout="wide")

SUGGESTED_QUESTIONS = [
    ("&#128222;", "Contact", "How can I contact QuantNexs?"),
    ("&#129302;", "Products", "What does CareVoice AI do?"),
    ("&#127891;", "Internships", "What internship tracks can I choose from?"),
    ("&#9201;", "Programmes", "How long is a technology learning path?"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=Space+Grotesk:wght@400;500;700&family=DM+Mono:wght@400;500&display=swap');
:root{
  --ink:#111111; --paper:#F4F0E6; --white:#FFFFFF;
  --lime:#C6FF3D; --pink:#FF5CAA; --blue:#3D5BFF; --yellow:#FFD23F; --lilac:#CDBBFF;
  --disp:"Bricolage Grotesque","Arial Black",Arial,sans-serif;
  --body:"Space Grotesk",Arial,sans-serif;
  --mono:"DM Mono",ui-monospace,Consolas,monospace;
}
html{scroll-behavior:smooth;}
html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stChatInput"] *{font-family:var(--body);}
*, *::before, *::after{box-sizing:border-box;}
.stApp{
  background-color:var(--paper);
  background-image:radial-gradient(rgba(17,17,17,.16) 1.2px, transparent 1.2px);
  background-size:22px 22px; color:var(--ink);
  overflow-x:hidden;
}
header[data-testid="stHeader"]{
  background:linear-gradient(to bottom, var(--paper) 65%, rgba(244,240,230,0));
  pointer-events:none;
}
header[data-testid="stHeader"] *{pointer-events:auto;}
#MainMenu, footer{visibility:hidden;}
.block-container{max-width:960px; padding:clamp(1.2rem, 3vw, 2rem) clamp(.85rem, 3vw, 1.5rem) 8rem;}
div[data-testid="stBottom"], div[data-testid="stBottom"] > div{background:transparent !important;}
div[data-testid="stBottom"]{
  background:linear-gradient(to top, var(--paper) 68%, rgba(244,240,230,0)) !important;
  padding-top:14px !important;
  padding-bottom:max(10px, env(safe-area-inset-bottom)) !important;
}
div[data-testid="stBottomBlockContainer"]{
  background:transparent !important;
  max-width:960px;
  padding-left:clamp(.85rem, 3vw, 1.5rem) !important;
  padding-right:clamp(.85rem, 3vw, 1.5rem) !important;
}

/* ---------- ticker ---------- */
.ticker{
  overflow:hidden; white-space:nowrap; background:var(--ink); color:var(--lime);
  border:2.5px solid var(--ink); border-radius:12px; transform:rotate(-.6deg); margin-bottom:24px;
  max-width:100%;
}
.track{display:inline-block; padding:8px 0; animation:slide 28s linear infinite; will-change:transform;
  font-family:var(--mono); font-size:clamp(.7rem, 1.6vw, .8rem); letter-spacing:.08em; text-transform:uppercase;}
.track span{margin:0 18px;} .track b{color:var(--pink);}
@keyframes slide{from{transform:translateX(0)} to{transform:translateX(-50%)}}
@keyframes fadeUp{from{opacity:0; transform:translateY(8px)} to{opacity:1; transform:translateY(0)}}

/* ---------- hero ---------- */
.titlerow{display:flex; align-items:center; gap:12px 16px; flex-wrap:wrap;}
.display{
  font-family:var(--disp) !important; font-weight:800 !important; letter-spacing:-.04em; line-height:.98;
  font-size:clamp(2.2rem, 7vw, 4.2rem); margin:0; color:var(--ink);
}
.display strong, .sb-brand strong{font-family:var(--disp) !important; font-weight:800 !important;}
.hl{background:linear-gradient(transparent 58%, var(--lime) 58%, var(--lime) 92%, transparent 92%); padding:0 6px;}
.sticker{
  display:inline-block; font-family:var(--mono); font-weight:500; font-size:.78rem; text-transform:uppercase;
  padding:6px 12px; border:2.5px solid var(--ink); border-radius:10px; box-shadow:4px 4px 0 var(--ink);
}
.sticker.s1{background:var(--pink); transform:rotate(4deg);}
.sticker.s2{background:var(--yellow); transform:rotate(-3deg);}
.sub{font-size:clamp(1rem, 2.2vw, 1.15rem); margin:18px 0 14px; max-width:640px; font-weight:500; line-height:1.5;}
.chips{display:flex; gap:8px; flex-wrap:wrap; margin-bottom:24px;}
.chip{
  font-family:var(--mono); font-size:.75rem; padding:4px 11px; border:2px solid var(--ink); border-radius:999px;
  background:var(--white); display:inline-flex; align-items:center; gap:7px; max-width:100%;
}
.chip.good{background:var(--lime);} .chip.warn{background:var(--yellow);}
.live{width:9px; height:9px; border-radius:50%; background:#13C25A; border:2px solid var(--ink);
  animation:blink 1.4s ease-in-out infinite;}
@keyframes blink{50%{opacity:.25}}

/* ---------- welcome ---------- */
.welcome{
  background:var(--yellow); border:2.5px solid var(--ink); border-radius:20px; box-shadow:7px 7px 0 var(--ink);
  padding:24px 28px; margin:0 6px 28px 0; position:relative;
  animation:fadeUp .24s ease-out both;
}
.welcome h3{font-family:var(--disp); font-size:clamp(1.35rem, 3.6vw, 1.9rem); letter-spacing:-.02em; margin:0 0 8px; padding:0;}
.welcome p{margin:0; font-size:clamp(.95rem, 2vw, 1.02rem); line-height:1.55; max-width:680px; font-weight:500;}
.welcome .sticker{position:absolute; right:22px; top:-16px;}
.try{font-family:var(--mono); text-transform:uppercase; letter-spacing:.14em; font-size:.8rem; margin:0 0 12px 2px;}

div[class*="st-key-suggest_"], div[class*="st-key-suggest_"] .stButton{width:100%;}
div[class*="st-key-suggest_"] button{
  width:100%; min-height:84px; justify-content:flex-start; text-align:left; white-space:normal;
  padding:14px 18px; border:2.5px solid var(--ink); border-radius:16px; color:var(--ink);
  box-shadow:5px 5px 0 var(--ink);
  transition:transform .14s cubic-bezier(.2,.8,.2,1), box-shadow .14s cubic-bezier(.2,.8,.2,1);
}
div[class*="st-key-suggest_"] button p{white-space:normal !important; overflow:visible !important; text-overflow:clip !important; font-family:var(--disp); font-weight:700; font-size:clamp(.98rem, 2vw, 1.12rem); line-height:1.25; text-align:left;}
div[class*="st-key-suggest_"] button:hover{transform:translate(-2px,-2px); box-shadow:8px 8px 0 var(--ink); color:var(--ink); border-color:var(--ink);}
div[class*="st-key-suggest_"] button:active{transform:translate(3px,3px); box-shadow:1px 1px 0 var(--ink);}
.st-key-suggest_0 button{background:var(--pink);}
.st-key-suggest_1 button{background:var(--lime);}
.st-key-suggest_2 button{background:var(--lilac);}
.st-key-suggest_3 button{background:var(--white);}

/* ---------- chat ---------- */
div[data-testid="stChatMessage"]{background:transparent; border:none; padding:8px 0; gap:14px;}
div[data-testid^="stChatMessageAvatar"]{
  width:42px; height:42px; border-radius:12px; border:2.5px solid var(--ink); box-shadow:3px 3px 0 var(--ink); flex:none;
}
div[data-testid^="stChatMessageAvatar"] *{color:var(--ink) !important;}
div[data-testid="stChatMessageAvatarUser"]{background:var(--pink);}
div[data-testid="stChatMessageAvatarAssistant"]{background:var(--lime);}

.bubble-user{
  display:inline-block; max-width:100%; padding:11px 18px; background:var(--blue); color:#fff; font-weight:700; font-size:1.05rem;
  border:2.5px solid var(--ink); border-radius:16px 16px 4px 16px; box-shadow:5px 5px 0 var(--ink);
  overflow-wrap:anywhere; word-break:break-word; animation:fadeUp .18s ease-out both;
}
.answer{
  background:var(--white); border:2.5px solid var(--ink); border-radius:4px 20px 20px 20px;
  box-shadow:7px 7px 0 var(--ink); padding:18px 22px; font-size:clamp(.98rem, 2vw, 1.08rem); line-height:1.7; font-weight:500;
  overflow-wrap:anywhere; word-break:break-word; animation:fadeUp .22s ease-out both;
}
.answer strong{font-weight:700;}
.answer code{font-family:var(--mono); font-size:.9em; background:var(--paper); padding:1px 6px; border:1.5px solid var(--ink); border-radius:6px;}
.answer.refusal{background:var(--pink);}
.nope{
  display:inline-block; font-family:var(--mono); text-transform:uppercase; font-size:.78rem; font-weight:500;
  background:var(--ink); color:var(--white); padding:4px 11px; border-radius:8px; margin-bottom:10px;
  transform:rotate(-2deg);
}
.cite{
  display:inline-flex; align-items:center; justify-content:center; min-width:22px; height:22px; padding:0 5px; margin:0 3px;
  font-family:var(--mono); font-size:.74rem; font-weight:500; vertical-align:2px;
  background:var(--lime); border:2px solid var(--ink); border-radius:7px; box-shadow:2px 2px 0 var(--ink);
}
.why{font-family:var(--mono); font-size:.78rem; margin:14px 2px 0; overflow-wrap:anywhere;}
.meta{display:flex; gap:9px; flex-wrap:wrap; margin:18px 0 6px 2px;}

/* ---------- receipts (sources) ---------- */
.src-title{font-family:var(--mono); text-transform:uppercase; letter-spacing:.14em; font-size:.8rem; margin:24px 2px 10px;}
details.src{
  margin:0 6px 12px 0; background:var(--white); border:2.5px solid var(--ink); border-radius:14px;
  box-shadow:4px 4px 0 var(--ink); overflow:hidden;
  transition:background-color .15s ease, box-shadow .15s ease;
  animation:fadeUp .22s ease-out both;
}
details.src[open]{background:#FFFBE6;}
details.src summary{list-style:none; cursor:pointer; padding:11px 14px; display:flex; align-items:center; gap:10px 12px; flex-wrap:wrap;}
details.src summary::-webkit-details-marker{display:none;}
details.src summary::after{content:"+"; margin-left:6px; font-family:var(--mono); font-weight:500; font-size:1.3rem; flex:none;}
details.src[open] summary::after{content:"-";}
.ref{
  width:28px; height:28px; display:inline-flex; align-items:center; justify-content:center; flex:none;
  font-family:var(--mono); font-weight:500; background:var(--pink); border:2px solid var(--ink); border-radius:8px;
}
.srcmeta{flex:1 1 180px; min-width:0;}
.fname{font-weight:700; font-size:.95rem; overflow-wrap:anywhere;}
.loc{font-family:var(--mono); font-size:.74rem; opacity:.75;}
.simwrap{display:flex; align-items:center; gap:8px; margin-left:auto;}
.bar{display:block; width:110px; height:14px; border:2px solid var(--ink); border-radius:99px; background:var(--white); overflow:hidden;}
.fill{display:block; height:100%; background:var(--lime); border-right:2px solid var(--ink);}
.simnum{font-family:var(--mono); font-size:.78rem; font-weight:500; min-width:62px;}
.srctext{
  margin:0; padding:14px 16px; border-top:2.5px dashed var(--ink); font-family:var(--mono); font-size:.84rem;
  line-height:1.65; overflow-wrap:anywhere; word-break:break-word;
}

/* ---------- expander (everything retrieved) ---------- */
div[data-testid="stExpander"]{border:2.5px solid var(--ink); border-radius:14px; background:var(--white); box-shadow:4px 4px 0 var(--ink); margin-right:6px;}
div[data-testid="stExpander"] summary{font-family:var(--mono); font-size:.85rem;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:var(--lilac); border-right:3px solid var(--ink);}
section[data-testid="stSidebar"] *{color:var(--ink);}
.sb-brand{font-family:var(--disp); font-weight:800; font-size:1.7rem; letter-spacing:-.03em; line-height:1;}
.sb-brand span{background:var(--lime); padding:0 5px;}
.sb-h{font-family:var(--mono); text-transform:uppercase; letter-spacing:.14em; font-size:.74rem; margin:22px 0 9px;}
.tiles{display:grid; grid-template-columns:repeat(3,1fr); gap:9px;}
.tile{border:2.5px solid var(--ink); border-radius:12px; padding:8px 4px; text-align:center; box-shadow:3px 3px 0 var(--ink);}
.tile:nth-child(1){background:var(--yellow);} .tile:nth-child(2){background:var(--pink);} .tile:nth-child(3){background:var(--lime);}
.tile .n{font-family:var(--disp); font-weight:800; font-size:1.7rem; line-height:1.1;}
.tile .l{font-family:var(--mono); font-size:.62rem; text-transform:uppercase; letter-spacing:.08em;}
.doc{
  font-family:var(--mono); font-size:.72rem; background:var(--white); border:2px solid var(--ink); border-radius:10px;
  padding:7px 10px; margin-bottom:7px; overflow-wrap:anywhere;
}
.kv{display:flex; justify-content:space-between; gap:10px; font-size:.8rem; padding:6px 0; border-bottom:2px dotted rgba(17,17,17,.5);}
.kv span:first-child{font-family:var(--mono); opacity:.75;} .kv span:last-child{font-weight:700; text-align:right; overflow-wrap:anywhere;}
section[data-testid="stSidebar"] .stButton button{
  width:100%; background:var(--white); border:2.5px solid var(--ink); border-radius:12px; box-shadow:4px 4px 0 var(--ink);
  font-weight:700; transition:transform .14s cubic-bezier(.2,.8,.2,1), box-shadow .14s cubic-bezier(.2,.8,.2,1), background-color .14s ease;
}
section[data-testid="stSidebar"] .stButton button:hover{transform:translate(-2px,-2px); box-shadow:6px 6px 0 var(--ink); border-color:var(--ink); color:var(--ink); background:var(--lime);}
section[data-testid="stSidebar"] .stButton button:active{transform:translate(3px,3px); box-shadow:1px 1px 0 var(--ink);}

/* ---------- input ---------- */
div[data-testid="stChatInput"]{
  background:var(--white); border:2.5px solid var(--ink); border-radius:16px; box-shadow:6px 6px 0 var(--ink);
  transition:box-shadow .16s ease, transform .16s ease;
}
div[data-testid="stChatInput"] > div, div[data-testid="stChatInput"] textarea{background:transparent !important; border:none !important; box-shadow:none !important;}
div[data-testid="stChatInput"] textarea{color:var(--ink) !important; font-weight:500;}
div[data-testid="stChatInput"]:focus-within{box-shadow:6px 6px 0 var(--pink); transform:translateY(-1px);}
div[data-testid="stChatInput"] button{
  background:var(--lime) !important; border:2px solid var(--ink) !important; border-radius:10px !important; color:var(--ink) !important;
  transition:transform .12s ease;
}
div[data-testid="stChatInput"] button:hover{transform:scale(1.04);}
div[data-testid="stChatInput"] button svg{fill:var(--ink) !important;}

/* ---------- responsive (tablets & phones) ---------- */
@media (max-width: 900px){
  .block-container{padding-top:2.2rem;}
  .welcome{margin-right:4px; box-shadow:5px 5px 0 var(--ink);}
  .answer{box-shadow:5px 5px 0 var(--ink);}
}

@media (max-width: 640px){
  .block-container{padding:2.2rem .75rem 7.2rem;}
  .ticker{margin-bottom:18px; transform:none;}
  .sticker{font-size:.7rem; padding:4px 9px; box-shadow:3px 3px 0 var(--ink);}
  .chips{margin-bottom:18px; gap:6px;}
  .chip{font-size:.7rem; padding:3px 9px;}
  .welcome{padding:20px 16px 16px; margin:0 0 22px 0; border-radius:16px; box-shadow:4px 4px 0 var(--ink);}
  .welcome .sticker{right:12px; top:-12px;}
  div[class*="st-key-suggest_"] button{min-height:64px; padding:12px 14px; border-radius:14px; box-shadow:4px 4px 0 var(--ink);}
  div[data-testid="stChatMessage"]{gap:10px; padding:6px 0;}
  div[data-testid^="stChatMessageAvatar"]{width:34px; height:34px; border-radius:10px;}
  .bubble-user{padding:9px 14px; font-size:.96rem; box-shadow:4px 4px 0 var(--ink);}
  .answer{padding:14px 15px; border-radius:4px 16px 16px 16px; box-shadow:4px 4px 0 var(--ink); line-height:1.6;}
  details.src{margin:0 0 10px 0; box-shadow:3px 3px 0 var(--ink);}
  details.src summary{padding:10px 12px; gap:8px 10px;}
  .srcmeta{flex:1 1 calc(100% - 70px);}
  .fname{font-size:.86rem;}
  .simwrap{order:4; width:100%; margin-left:0; padding-left:38px;}
  .bar{flex:1; max-width:140px;}
  details.src summary::after{margin-left:auto;}
  .srctext{padding:12px; font-size:.78rem;}
  div[data-testid="stExpander"]{margin-right:0; box-shadow:3px 3px 0 var(--ink);}
  div[data-testid="stChatInput"]{border-radius:14px; box-shadow:4px 4px 0 var(--ink);}
  div[data-testid="stChatInput"]:focus-within{box-shadow:4px 4px 0 var(--pink);}
}

@media (prefers-reduced-motion: reduce){
  html{scroll-behavior:auto;}
  .track, .live, .welcome, .bubble-user, .answer, details.src{animation:none !important;}
  *{transition:none !important;}
}
</style>
"""


@st.cache_resource(show_spinner="Loading knowledge base and models...")
def get_pipeline():
    from src.rag_pipeline import RAGPipeline

    return RAGPipeline()


def load_pipeline():
    """Return the pipeline, or None if the vector index has not been built yet."""
    try:
        return get_pipeline()
    except FileNotFoundError:
        return None


def flat(markup):
    """Collapse HTML to one line so Streamlit's markdown parser never treats it as a code block."""
    return re.sub(r">\s+<", "><", " ".join(markup.split()))


def with_citations(text):
    """Escape HTML, render basic Markdown (**bold**, *italic*, `code`, bullets), and turn [1] into badges."""
    safe = html.escape(text).strip()
    safe = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", safe)
    safe = re.sub(r"(?m)^[-*]\s+", "&bull; ", safe)

    def badges(match):
        nums = re.findall(r"\d+", match.group(1))
        return "".join(f'<span class="cite">{n}</span>' for n in nums)

    safe = re.sub(r"\[([\d,\s]+)\]", badges, safe)
    return safe.replace("\n", "<br>")


def render_header(pipeline):
    ready = pipeline is not None
    status = (
        '<span class="chip good"><span class="live"></span>index ready</span>'
        if ready
        else '<span class="chip warn">no index yet</span>'
    )
    chunks = f'<span class="chip">{len(pipeline.retriever.chunks)} chunks</span>' if ready else ""
    items = "".join(
        f"<span>{t}</span><b>&#9733;</b>"
        for t in [
            "answers only from the docs",
            "sources on every reply",
            "no cap, no made-up facts",
            "ask about products",
            "internships and learning paths",
            "contact and collaboration",
        ]
    )
    st.markdown(
        flat(f"""
        <div class="ticker"><div class="track">{items}{items}{items}{items}</div></div>
        <div class="titlerow"><h1 class="display"><strong>Ask <span class="hl">Quantnexs</span></strong></h1>
        <span class="sticker s1">RAG bot</span><span class="sticker s2">docs only</span></div>
        <p class="sub">Ask anything about QuantNexs. I answer from the company documents and show the exact
        passage I used. If it is not in the docs, I will say so.</p>
        <div class="chips">{status}{chunks}
        <span class="chip">{html.escape(llm_label())}</span><span class="chip">FAISS search</span></div>
        """),
        unsafe_allow_html=True,
    )


def render_sidebar(pipeline):
    with st.sidebar:
        st.markdown(
            '<div class="sb-brand"><strong>Ask <span>Quantnexs</span></strong></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sb-h">the knowledge base</div>', unsafe_allow_html=True)
        if pipeline is None:
            st.warning("No vector index found yet. Add PDFs below and click 'Rebuild index'.")
        else:
            chunks = pipeline.retriever.chunks
            files = sorted({c["source"] for c in chunks})
            n_pages = len({(c["source"], c["page"]) for c in chunks})
            st.markdown(
                flat(f"""
                <div class="tiles">
                  <div class="tile"><div class="n">{len(files)}</div><div class="l">docs</div></div>
                  <div class="tile"><div class="n">{n_pages}</div><div class="l">pages</div></div>
                  <div class="tile"><div class="n">{len(chunks)}</div><div class="l">chunks</div></div>
                </div>
                """),
                unsafe_allow_html=True,
            )
            st.markdown('<div class="sb-h">the docs</div>', unsafe_allow_html=True)
            st.markdown(
                "".join(f'<div class="doc">{html.escape(name)}</div>' for name in files),
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sb-h">under the hood</div>', unsafe_allow_html=True)
        st.markdown(
            flat(f"""
            <div class="kv"><span>Embeddings</span><span>{html.escape(EMBEDDING_MODEL.split('/')[-1])}</span></div>
            <div class="kv"><span>LLM</span><span>{html.escape(llm_label())}</span></div>
            <div class="kv"><span>Chunking</span><span>{CHUNK_SIZE} / {CHUNK_OVERLAP} overlap</span></div>
            <div class="kv"><span>Retrieval</span><span>top-{TOP_K}</span></div>
            <div class="kv"><span>Relevance gate</span><span>{SIMILARITY_THRESHOLD}</span></div>
            """),
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sb-h">controls</div>', unsafe_allow_html=True)
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

        with st.expander("Manage documents"):
            uploaded = st.file_uploader("Add PDF documents", type="pdf", accept_multiple_files=True)
            if uploaded and st.button("Save uploaded PDFs"):
                DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
                for f in uploaded:
                    (DOCUMENTS_DIR / Path(f.name).name).write_bytes(f.getbuffer())
                st.success(f"Saved {len(uploaded)} file(s). Click 'Rebuild index' to use them.")

            if st.button("Rebuild index"):
                with st.spinner("Reading PDFs, creating embeddings and saving the index..."):
                    from src.vector_store import build_and_save

                    build_and_save()
                st.cache_resource.clear()
                st.rerun()


def source_card_html(s):
    score = max(0.0, min(float(s["score"]), 1.0))
    body = html.escape(s["text"]).replace("\n", "<br>")
    return flat(f"""
    <details class="src">
      <summary>
        <span class="ref">{s['ref']}</span>
        <span class="srcmeta"><div class="fname">{html.escape(s['source'])}</div>
        <div class="loc">Page {s['page']} &middot; Chunk {s['chunk_number']:02d}</div></span>
        <span class="simwrap"><span class="bar"><span class="fill" style="display:block;width:{score*100:.0f}%"></span></span>
        <span class="simnum">similarity {score:.2f}</span></span>
      </summary>
      <div class="srctext">{body}</div>
    </details>
    """)


def render_assistant(msg):
    retrieved = msg["retrieved"]

    if msg["refused"]:
        if msg["reason"] == "low_similarity":
            best = retrieved[0].get("gate_score", retrieved[0]["score"]) if retrieved else 0.0
            why = (
                f"No document passage was similar enough to this question "
                f"(best similarity {best:.2f}, threshold {SIMILARITY_THRESHOLD})."
            )
        else:
            why = "Related passages were found, but they do not contain the answer."
        st.markdown(
            flat(f"""
            <div class="answer refusal">
              <div class="nope">nope &middot; not in my docs</div><br>
              {html.escape(msg['content'])}
            </div>
            <div class="why">{html.escape(why)}</div>
            """),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="answer">{with_citations(msg["content"])}</div>', unsafe_allow_html=True)
        if msg["sources"]:
            cards = "".join(source_card_html(s) for s in msg["sources"])
            st.markdown(f'<div class="src-title">receipts (sources used)</div>{cards}', unsafe_allow_html=True)

    chips = [f'<span class="chip">{msg["latency"]:.1f}s</span>']
    if not msg["refused"]:
        chips.insert(0, f'<span class="chip good">grounded in {len(msg["sources"])} source(s)</span>')
    st.markdown(f'<div class="meta">{"".join(chips)}</div>', unsafe_allow_html=True)

    if retrieved:
        with st.expander("everything the search pulled up"):
            cards = "".join(
                source_card_html({"ref": i + 1, **r}) for i, r in enumerate(retrieved)
            )
            st.markdown(cards, unsafe_allow_html=True)


def render_welcome():
    st.markdown(
        flat("""
        <div class="welcome"><span class="sticker s1">start here</span>
          <h3>hey, ask me anything about QuantNexs</h3>
          <p>Products, internships, learning paths, technology areas, collaboration, contact details.
          I only use the loaded documents, so if something is not covered I will tell you
          instead of guessing.</p>
        </div>
        <div class="try">pick one or type your own</div>
        """),
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, (icon, tag, q) in enumerate(SUGGESTED_QUESTIONS):
        if cols[i % 2].button(q, key=f"suggest_{i}"):
            st.session_state.pending = q
            st.rerun()


def main():
    st.markdown(CSS, unsafe_allow_html=True)

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)

    pipeline = load_pipeline()
    render_header(pipeline)
    render_sidebar(pipeline)
    if pipeline is None:
        st.info("The knowledge base is empty. Use 'Manage documents' in the sidebar to build the index.")
        return

    pending = st.session_state.pending
    st.session_state.pending = None
    typed = st.chat_input("Ask a question about the documents...")
    question = typed or pending

    if not st.session_state.messages and not question:
        render_welcome()

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(f'<div class="bubble-user">{html.escape(msg["content"])}</div>', unsafe_allow_html=True)
        else:
            with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                render_assistant(msg)

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(f'<div class="bubble-user">{html.escape(question)}</div>', unsafe_allow_html=True)

        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            try:
                with st.spinner("digging through the docs..."):
                    result = pipeline.ask(question)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

            msg = {
                "role": "assistant",
                "content": result["answer"],
                "refused": result["refused"],
                "reason": result["reason"],
                "sources": result["sources"],
                "retrieved": result["retrieved"],
                "latency": result["latency"],
            }
            render_assistant(msg)
        st.session_state.messages.append(msg)


main()
