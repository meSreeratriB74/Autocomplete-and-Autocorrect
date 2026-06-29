import html

import streamlit as st
import pandas as pd

from src.preprocess import preprocess_dataframe
from src.autocomplete import build_bigram, autocomplete
from src.autocorrect import build_vocab, fast_autocorrect

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Autocomplete & Autocorrect",
    page_icon="🖋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# THEME — "Ink & Paper"
# A dark inkwell sidebar, a light paper canvas, a red
# proofreading mark for corrections, emerald for predictions.
# =====================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,500;0,600;0,700;1,500&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {
        --ink: #1B2A4A;
        --ink-light: #28406B;
        --ink-soft: #3A5A8C;
        --paper: #F5F6F9;
        --surface: #FFFFFF;
        --border: #E3E6EC;
        --text: #1B2A4A;
        --text-muted: #647089;
        --correct: #C0392B;
        --correct-soft: #FBEAE8;
        --predict: #1F7A5C;
        --predict-soft: #E6F4EE;

        /* gradients */
        --grad-brand: linear-gradient(135deg, #2541B2 0%, #6D5BD0 55%, #B4439A 100%);
        --grad-predict: linear-gradient(135deg, #0EA98B 0%, #14B8C4 100%);
        --grad-correct: linear-gradient(135deg, #F2542D 0%, #C0392B 100%);
        --grad-sidebar: linear-gradient(165deg, #16213A 0%, #1B2A4A 38%, #2C2E63 78%, #3A2C5E 100%);
        --grad-paper: linear-gradient(160deg, #F7F8FC 0%, #EFF1FA 50%, #F6EFF6 100%);
        --grad-button: linear-gradient(135deg, #4338CA 0%, #7C3AED 100%);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--text);
    }

    h1, h2, h3, .hero-title { font-family: 'Lora', serif; }

    .stApp { background: var(--grad-paper); }

    .main .block-container {
        max-width: 1180px;
        padding-top: 2.25rem;
        padding-bottom: 3rem;
    }

    /* ---------- Sidebar ("inkwell") ---------- */
    [data-testid="stSidebar"] {
        background: var(--grad-sidebar);
        border-right: none;
    }
    [data-testid="stSidebar"] * { color: #EDF1F8; }
    [data-testid="stSidebarContent"] { padding: 1.75rem 1.4rem; }

    .brand-mark {
        font-family: 'Lora', serif;
        font-size: 1.15rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        margin-bottom: 0.15rem;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #9FB0CC;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 1.4rem;
    }
    .side-divider {
        border: none;
        border-top: 1px solid rgba(255,255,255,0.12);
        margin: 1.1rem 0;
    }
    .side-eyebrow {
        font-size: 0.72rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #9FB0CC;
        margin-bottom: 0.7rem;
    }
    .stat-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.6rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .stat-card .label { font-size: 0.82rem; color: #C7D2E6; display: flex; align-items: center; gap: 0.5rem; }
    .stat-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
        box-shadow: 0 0 8px 1px currentColor;
    }
    .stat-dot.dot-a { background: linear-gradient(135deg, #6D5BD0, #B4439A); }
    .stat-dot.dot-b { background: linear-gradient(135deg, #14B8C4, #4F46E5); }
    .stat-dot.dot-c { background: var(--grad-predict); }
    .stat-card .value {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        font-size: 0.95rem;
        color: #FFFFFF;
    }
    .built-badge {
        font-size: 0.75rem;
        color: #9FB0CC;
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 8px;
        padding: 0.55rem 0.7rem;
        text-align: center;
        line-height: 1.4;
    }

    /* ---------- Hero ---------- */
    .hero-wrap { position: relative; padding: 1.6rem 0 0.5rem 0; }
    .hero-mesh {
        position: absolute;
        inset: -50px -6% auto -6%;
        height: 340px;
        background:
            radial-gradient(38% 65% at 12% 25%, rgba(67,56,202,0.20), transparent 70%),
            radial-gradient(32% 55% at 88% 8%, rgba(180,67,154,0.16), transparent 70%),
            radial-gradient(40% 60% at 55% 85%, rgba(14,185,139,0.14), transparent 70%);
        filter: blur(28px);
        z-index: 0;
        pointer-events: none;
    }
    .hero-content { position: relative; z-index: 1; }
    .eyebrow {
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--text-muted);
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.55rem;
        font-weight: 600;
        line-height: 1.2;
        margin-bottom: 0.85rem;
        background: var(--grad-brand);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        color: transparent;
        display: inline-block;
    }
    .squiggle {
        -webkit-text-fill-color: var(--ink);
        color: var(--ink);
        background: none;
        text-decoration: underline wavy var(--correct);
        text-decoration-thickness: 3px;
        text-underline-offset: 6px;
    }
    .hero-sub {
        font-size: 1.02rem;
        color: var(--text-muted);
        max-width: 640px;
        line-height: 1.6;
        margin-bottom: 1.3rem;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.55rem; margin-bottom: 0.5rem; }
    .pill {
        font-size: 0.8rem;
        font-weight: 500;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background: var(--surface);
        color: var(--text-muted);
    }
    .pill-predict { border-color: rgba(14,185,139,0.4); color: var(--predict); background: linear-gradient(135deg, rgba(14,185,139,0.12), rgba(20,184,196,0.1)); }
    .pill-correct { border-color: rgba(192,57,43,0.4); color: var(--correct); background: linear-gradient(135deg, rgba(242,84,45,0.12), rgba(192,57,43,0.1)); }
    .pill-brand { border-color: rgba(109,91,208,0.4); color: #5B4DB8; background: linear-gradient(135deg, rgba(67,56,202,0.1), rgba(180,67,154,0.08)); }

    hr.section-rule {
        border: none;
        border-top: 1px solid var(--border);
        margin: 2rem 0 1.6rem 0;
    }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.8rem;
        border-bottom: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.6rem;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 0.95rem;
        color: var(--text-muted);
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: var(--ink) !important;
        border-style: solid !important;
        border-width: 0 0 3px 0 !important;
        border-image: var(--grad-brand) 1 !important;
    }

    /* ---------- Cards ---------- */
    .panel {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.5rem 1.6rem;
        box-shadow: 0 1px 2px rgba(27,42,74,0.04), 0 6px 16px rgba(27,42,74,0.05);
        margin-bottom: 1.4rem;
    }
    .panel-label {
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 0.9rem;
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
    }
    .panel-label::before {
        content: "";
        width: 14px;
        height: 14px;
        border-radius: 4px;
        display: inline-block;
    }
    .panel-label.predict { color: var(--predict); }
    .panel-label.predict::before { background: var(--grad-predict); }
    .panel-label.correct { color: var(--correct); }
    .panel-label.correct::before { background: var(--grad-correct); }

    .step-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        height: 100%;
        box-shadow: 0 1px 2px rgba(27,42,74,0.03), 0 8px 20px rgba(27,42,74,0.04);
    }
    .step-card .accent-bar { height: 5px; width: 42px; border-radius: 3px; margin-bottom: 0.9rem; }
    .step-card .accent-bar.predict { background: var(--grad-predict); }
    .step-card .accent-bar.correct { background: var(--grad-correct); }
    .step-card h3 { font-size: 1.15rem; margin-bottom: 0.9rem; color: var(--ink); }
    .step-row { display: flex; gap: 0.7rem; margin-bottom: 0.7rem; align-items: flex-start; }
    .step-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text-muted);
        min-width: 1.6rem;
    }
    .step-text { font-size: 0.92rem; color: var(--text); line-height: 1.5; }

    /* ---------- Results ---------- */
    .results-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.4rem 1.2rem;
    }
    .result-row {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        padding: 0.75rem 0;
        border-bottom: 1px solid var(--border);
    }
    .result-row:last-child { border-bottom: none; }
    .rank-badge {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.82rem;
        width: 1.8rem;
        height: 1.8rem;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        color: #FFFFFF;
    }
    .rank-badge.predict { background: var(--grad-predict); box-shadow: 0 3px 8px rgba(14,185,139,0.3); }
    .rank-badge.correct { background: var(--grad-correct); box-shadow: 0 3px 8px rgba(192,57,43,0.3); }
    .result-word {
        font-weight: 600;
        font-size: 1rem;
        color: var(--ink);
        min-width: 130px;
    }
    .freq-bar-track {
        flex: 1;
        height: 8px;
        background: var(--paper);
        border-radius: 6px;
        overflow: hidden;
    }
    .freq-bar-fill { height: 100%; background: var(--grad-predict); border-radius: 6px; }
    .freq-count {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: var(--text-muted);
        min-width: 64px;
        text-align: right;
    }
    .did-you-mean {
        font-size: 0.88rem;
        color: var(--text-muted);
        padding: 0.8rem 0 0.4rem 0;
    }
    .wrong-word {
        text-decoration: line-through wavy var(--correct);
        text-decoration-thickness: 2px;
        color: var(--text);
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ---------- Inputs & buttons ---------- */
    .stTextInput input {
        border-radius: 9px;
        border: 1px solid var(--border);
        padding: 0.55rem 0.8rem;
    }
    .stTextInput input:focus {
        border-color: #7C3AED;
        box-shadow: 0 0 0 3px rgba(124,58,237,0.15);
    }
    .stButton > button {
        background: var(--grad-button);
        color: #FFFFFF;
        border: none;
        border-radius: 9px;
        font-weight: 600;
        padding: 0.55rem 1.4rem;
        box-shadow: 0 4px 14px rgba(76,29,149,0.25);
        transition: box-shadow 0.15s ease, transform 0.15s ease;
    }
    .stButton > button:hover {
        color: #FFFFFF;
        box-shadow: 0 6px 18px rgba(76,29,149,0.38);
        transform: translateY(-1px);
    }

    [data-testid="stAlert"] { border-radius: 10px; }

    .footer-line {
        text-align: center;
        font-size: 0.82rem;
        color: var(--text-muted);
        padding-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_dataset():

    df = pd.read_csv("data/processed/text_corpus.csv")

    df = preprocess_dataframe(df)

    bigram_freq = build_bigram(df["tokens"])

    vocab, word_freq = build_vocab(df["tokens"])

    return df, bigram_freq, vocab, word_freq


df, bigram_freq, vocab, word_freq = load_dataset()

total_words = sum(df["tokens"].apply(len))

# =====================================================
# RESULT RENDERERS
# =====================================================

def render_autocomplete_results(suggestions):
    """Builds a ranked, frequency-bar result panel for next-word suggestions.

    The markup is assembled as a single unbroken line (no embedded newlines
    or indentation). st.markdown runs the text through a CommonMark parser
    before allowing raw HTML, and any blank or whitespace-only line inside
    an HTML block ends that block — the next indented line then gets read
    as a literal code block instead of HTML. Keeping everything on one line
    sidesteps that entirely.
    """

    max_freq = max(freq for _, freq in suggestions) if suggestions else 1
    max_freq = max_freq or 1

    rows = []
    for i, (next_word, freq) in enumerate(suggestions, 1):
        pct = max(8, int((freq / max_freq) * 100))
        safe_word = html.escape(str(next_word))
        rows.append(
            f'<div class="result-row">'
            f'<div class="rank-badge predict">{i}</div>'
            f'<div class="result-word">{safe_word}</div>'
            f'<div class="freq-bar-track"><div class="freq-bar-fill" style="width:{pct}%;"></div></div>'
            f'<div class="freq-count">{freq:,}</div>'
            f'</div>'
        )

    return '<div class="results-card">' + "".join(rows) + '</div>'


def render_autocorrect_results(wrong_word, suggestions):
    """Builds a ranked correction panel in a proofreading-mark style.

    See the note in render_autocomplete_results: markup is kept on one
    line to avoid Streamlit's markdown-then-HTML parsing quirk.
    """

    safe_wrong = html.escape(str(wrong_word))

    rows = []
    for i, suggestion in enumerate(suggestions, 1):
        safe_sugg = html.escape(str(suggestion))
        rows.append(
            f'<div class="result-row">'
            f'<div class="rank-badge correct">{i}</div>'
            f'<div class="result-word">{safe_sugg}</div>'
            f'</div>'
        )

    header = (
        f'<div class="did-you-mean">Did you mean &nbsp;'
        f'<span class="wrong-word">{safe_wrong}</span> &rarr;</div>'
    )

    return '<div class="results-card">' + header + "".join(rows) + '</div>'


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        f"""
        <div class="brand-mark">🖋️ NLP Text Assistant</div>
        <div class="brand-sub">Autocomplete &amp; Autocorrect</div>
        <hr class="side-divider" />
        <div class="side-eyebrow">Corpus Stats</div>
        <div class="stat-card"><span class="label"><span class="stat-dot dot-a"></span>Vocabulary</span><span class="value">{len(vocab):,}</span></div>
        <div class="stat-card"><span class="label"><span class="stat-dot dot-b"></span>Sentences</span><span class="value">{len(df):,}</span></div>
        <div class="stat-card"><span class="label"><span class="stat-dot dot-c"></span>Total words</span><span class="value">{total_words:,}</span></div>
        <hr class="side-divider" />
        <div class="built-badge">Built with Python · NLP · Streamlit</div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# HERO
# =====================================================

st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-mesh"></div>
        <div class="hero-content">
            <div class="eyebrow">🖋️ NLP Text Assistant</div>
            <div class="hero-title">Type it. Predict it. <span class="squiggle">Correct</span> it.</div>
            <p class="hero-sub">
                A bigram language model predicts the most likely next word from your own corpus,
                while Levenshtein-distance scoring catches typos and ranks the closest real words —
                the same ideas behind modern keyboard suggestions and spell checkers.
            </p>
            <div class="pill-row">
                <span class="pill pill-predict">Bigram Language Model</span>
                <span class="pill pill-correct">Levenshtein Distance</span>
                <span class="pill pill-brand">Frequency Ranking</span>
            </div>
        </div>
    </div>
    <hr class="section-rule" />
    """,
    unsafe_allow_html=True,
)

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3 = st.tabs(
    [
        "Overview",
        "Autocomplete",
        "Autocorrect",
    ]
)

# =====================================================
# OVERVIEW
# =====================================================

with tab1:

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="step-card">
                <div class="accent-bar predict"></div>
                <h3>Autocomplete</h3>
                <div class="step-row"><span class="step-num">01</span><span class="step-text">Open the <strong>Autocomplete</strong> tab.</span></div>
                <div class="step-row"><span class="step-num">02</span><span class="step-text">Type a word from the vocabulary.</span></div>
                <div class="step-row"><span class="step-num">03</span><span class="step-text">Review next-word suggestions, ranked by how often that pair appears in the corpus.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="step-card">
                <div class="accent-bar correct"></div>
                <h3>Autocorrect</h3>
                <div class="step-row"><span class="step-num">01</span><span class="step-text">Open the <strong>Autocorrect</strong> tab.</span></div>
                <div class="step-row"><span class="step-num">02</span><span class="step-text">Type a misspelled word.</span></div>
                <div class="step-row"><span class="step-num">03</span><span class="step-text">Get the closest real words, ranked by edit distance and frequency.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =====================================================
# AUTOCOMPLETE
# =====================================================

with tab2:

    st.markdown('<div class="panel-label predict">Next-word prediction</div>', unsafe_allow_html=True)

    input_col, button_col = st.columns([4, 1])

    with input_col:
        word = st.text_input(
            "Enter a word",
            placeholder="Example: government",
            key="autocomplete",
            label_visibility="collapsed",
        )

    with button_col:
        get_suggestions = st.button("Get Suggestions", use_container_width=True)

    if get_suggestions:

        if word.strip() == "":

            st.warning("Please enter a word.")

        else:

            suggestions = autocomplete(
                word,
                bigram_freq
            )

            if suggestions:

                st.markdown(render_autocomplete_results(suggestions), unsafe_allow_html=True)

            else:

                st.error("No suggestions found.")

# =====================================================
# AUTOCORRECT
# =====================================================

with tab3:

    st.markdown('<div class="panel-label correct">Spell correction</div>', unsafe_allow_html=True)

    input_col, button_col = st.columns([4, 1])

    with input_col:
        wrong_word = st.text_input(
            "Enter a misspelled word",
            placeholder="Example: goverment",
            key="autocorrect",
            label_visibility="collapsed",
        )

    with button_col:
        correct_word = st.button("Correct Word", use_container_width=True)

    if correct_word:

        if wrong_word.strip() == "":

            st.warning("Please enter a word.")

        else:

            suggestions = fast_autocorrect(
                wrong_word,
                vocab,
                word_freq
            )

            if suggestions:

                st.markdown(
                    render_autocorrect_results(wrong_word, suggestions),
                    unsafe_allow_html=True,
                )

            else:

                st.error("No similar words found.")

# =====================================================
# FOOTER
# =====================================================

st.markdown('<hr class="section-rule" />', unsafe_allow_html=True)

st.markdown(
    '<div class="footer-line">Autocomplete &amp; Autocorrect using NLP &nbsp;·&nbsp; '
    'Python &nbsp;•&nbsp; Streamlit &nbsp;•&nbsp; Pandas</div>',
    unsafe_allow_html=True,
)
