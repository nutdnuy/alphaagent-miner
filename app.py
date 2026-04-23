"""AlphaAgent Miner — factor-agent demo for Tang et al. (2025).

Reproduces the *factor-agent + eval-lite* portion of AlphaAgent
(arXiv:2502.16789v2, KDD '25):
  hypothesis + alpha zoo → LLM generates N candidate factors →
  AST-based originality + LLM-judged alignment + complexity → ER score → rank.

Scope trim: skips backtesting and multi-round evolution. Single generation,
single eval pass. See README for extension paths.

Theme: QuantSeras (Material Dark + desaturated green).
"""

from __future__ import annotations

import ast
import os

import plotly.graph_objects as go
import streamlit as st
from langchain_openai import ChatOpenAI

from alphaagent_pipeline import (
    DEFAULT_ALPHA_ZOO,
    OPERATOR_LIBRARY,
    interpret_er,
    largest_common_subtree_size,
    mine_alphas,
    parse_expression,
    subtree_size,
    tree_signature,
)


# =============================================================================
# Helpers
# =============================================================================

def load_secret_key() -> str:
    """Resolve OPENAI_API_KEY: st.secrets → env var → empty (sidebar fallback)."""
    try:
        val = st.secrets.get("OPENAI_API_KEY", "")
        if val:
            return val
    except (FileNotFoundError, Exception):
        pass
    return os.getenv("OPENAI_API_KEY", "")


# =============================================================================
# AST pretty-print helpers (used by the winner's treemap)
# =============================================================================

def _node_label(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        fname = node.func.id.upper() if isinstance(node.func, ast.Name) else "CALL"
        return fname
    if isinstance(node, ast.BinOp):
        return {"Add": "+", "Sub": "−", "Mult": "×", "Div": "÷",
                "BitAnd": "&", "BitOr": "|"}.get(type(node.op).__name__, type(node.op).__name__)
    if isinstance(node, ast.UnaryOp):
        return {"USub": "−", "UAdd": "+", "Not": "¬", "Invert": "~"}.get(
            type(node.op).__name__, type(node.op).__name__
        )
    if isinstance(node, ast.Compare):
        return " ".join({
            "Lt": "<", "Gt": ">", "LtE": "≤", "GtE": "≥",
            "Eq": "=", "NotEq": "≠",
        }.get(type(o).__name__, type(o).__name__) for o in node.ops)
    if isinstance(node, ast.BoolOp):
        return {"And": "AND", "Or": "OR"}.get(type(node.op).__name__, type(node.op).__name__)
    if isinstance(node, ast.Name):
        return f"${node.id}"
    if isinstance(node, ast.Constant):
        return str(node.value)
    return type(node).__name__


def _node_color(node: ast.AST) -> str:
    if isinstance(node, (ast.Name, ast.Constant)):
        return "#69F0AE"  # leaves — green
    if isinstance(node, ast.Call):
        return "#03DAC6"  # operators — cyan
    return "#FFB74D"      # arithmetic/logic — amber


# =============================================================================
# Page config
# =============================================================================

st.set_page_config(
    page_title="AlphaAgent Miner",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# QuantSeras CSS — tokens copied from paper_to_LLM_App reference build
# =============================================================================

CUSTOM_CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

:root {
    --qs-bg: #121212;
    --qs-surface-1: #1D1D1D;
    --qs-surface-2: #212121;
    --qs-surface-3: #242424;
    --qs-primary: #69F0AE;
    --qs-primary-variant: #00C853;
    --qs-secondary: #03DAC6;
    --qs-profit: #00E676;
    --qs-loss: #FF5252;
    --qs-warning: #FFB74D;
    --qs-error: #CF6679;
    --qs-text-high: rgba(255,255,255,0.87);
    --qs-text-med: rgba(255,255,255,0.60);
    --qs-text-dis: rgba(255,255,255,0.38);
    --qs-border: rgba(255,255,255,0.08);
}

html, body, [class*="css"] {
    font-family: 'Inter', 'IBM Plex Sans', -apple-system, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 0% 0%, rgba(105, 240, 174, 0.06) 0%, transparent 45%),
        radial-gradient(circle at 100% 100%, rgba(3, 218, 198, 0.04) 0%, transparent 45%),
        var(--qs-bg);
    color: var(--qs-text-high);
}

/* Hero */
.qs-hero {
    text-align: center;
    padding: 1rem 0 1.25rem 0;
    border-bottom: 1px solid var(--qs-border);
    margin-bottom: 1.5rem;
}
.qs-hero h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -0.02em;
}
.qs-hero .tagline {
    color: var(--qs-text-med);
    font-size: 0.8rem;
    margin-top: 0.4rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.qs-hero .paper-ref {
    color: var(--qs-text-dis);
    font-size: 0.7rem;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--qs-surface-1);
    border-right: 1px solid var(--qs-border);
}
.qs-sidebar-brand {
    text-align: center;
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid var(--qs-border);
    margin-bottom: 0.75rem;
}
.qs-sidebar-brand h2 {
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.qs-sidebar-brand p {
    color: var(--qs-text-med);
    font-size: 0.7rem;
    margin-top: 0.2rem;
    letter-spacing: 0.05em;
}
.qs-section {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: var(--qs-text-med);
    margin: 1rem 0 0.4rem 0;
    font-weight: 700;
}

/* Input label */
.qs-input-label {
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--qs-text-med);
    font-weight: 600;
    margin-bottom: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
}
.qs-input-label.hyp { color: var(--qs-primary); }
.qs-input-label.zoo { color: var(--qs-secondary); }

/* ER score card */
.qs-mt-card {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
    margin: 1rem 0;
}
.qs-mt-score {
    font-size: 5rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    line-height: 1;
    letter-spacing: -0.04em;
    margin: 0.25rem 0;
}
.qs-mt-label {
    font-size: 0.75rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--qs-text-med);
    margin-bottom: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
}
.qs-mt-interp {
    color: var(--qs-text-high);
    font-size: 0.95rem;
    line-height: 1.55;
    margin-top: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--qs-border);
}
.qs-winner-expr {
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    border-radius: 6px;
    padding: 0.75rem 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    color: var(--qs-primary);
    text-align: left;
    margin-top: 1rem;
    word-break: break-word;
}

/* Stat chips */
.qs-stat-row {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 0.75rem;
}
.qs-stat {
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    border-radius: 6px;
    padding: 0.5rem 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--qs-text-med);
}
.qs-stat strong {
    color: var(--qs-text-high);
    font-weight: 700;
    margin-left: 0.35rem;
}
.qs-stat.good strong { color: var(--qs-profit); }
.qs-stat.warn strong { color: var(--qs-warning); }
.qs-stat.bad strong { color: var(--qs-loss); }

/* Buttons */
.stButton > button {
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    color: var(--qs-text-high);
    border-radius: 6px;
    font-weight: 500;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--qs-primary);
    color: var(--qs-primary);
    background: rgba(105, 240, 174, 0.08);
}
.stButton > button[kind="primary"] {
    background: var(--qs-primary);
    color: #000;
    border: none;
    font-weight: 700;
}
.stButton > button[kind="primary"]:hover {
    background: var(--qs-primary-variant);
    color: #000;
}

/* Inputs */
.stTextInput input,
.stTextArea textarea,
div[data-baseweb="select"] > div {
    background: var(--qs-surface-1) !important;
    border-color: var(--qs-border) !important;
    color: var(--qs-text-high) !important;
    font-family: 'Inter', monospace;
}
.stTextArea textarea {
    font-size: 0.88rem !important;
    line-height: 1.5 !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--qs-primary) !important;
}

/* Slider thumb */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--qs-primary) !important;
    border-color: var(--qs-primary) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
}

/* Feature cards (landing) */
.qs-feature {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
    padding: 1.25rem;
    height: 100%;
}
.qs-feature .icon { font-size: 1.8rem; margin-bottom: 0.5rem; }
.qs-feature h3 {
    color: var(--qs-primary);
    font-size: 0.95rem;
    margin: 0 0 0.5rem 0;
    font-family: 'JetBrains Mono', monospace;
}
.qs-feature p {
    color: var(--qs-text-med);
    font-size: 0.85rem;
    margin: 0;
    line-height: 1.5;
}

/* Expander */
[data-testid="stExpander"] {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
}

/* Tabs */
[data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: transparent;
}
[data-baseweb="tab"] {
    background: var(--qs-surface-1) !important;
    border-radius: 6px !important;
    padding: 0.5rem 1rem !important;
    color: var(--qs-text-med) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: var(--qs-surface-3) !important;
    color: var(--qs-primary) !important;
}

[data-testid="stAlert"] {
    background: var(--qs-surface-1) !important;
    border: 1px solid var(--qs-border) !important;
    border-left: 3px solid var(--qs-secondary) !important;
    border-radius: 8px !important;
}
[data-testid="stCaptionContainer"] { color: var(--qs-text-med) !important; }

/* Code blocks (markdown `…`) — green mono */
code {
    color: var(--qs-primary) !important;
    background: var(--qs-surface-2) !important;
    padding: 0.1rem 0.35rem;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Demo hypotheses — 3 scenarios each targeting a distinct market inefficiency
# =============================================================================

EXAMPLES: dict[str, dict] = {
    "📈 Range-volume compression (from paper Fig. 1)": {
        "description": (
            "Latent momentum-reversal signal ที่ paper ยกเป็น ตัวอย่างใน Figure 1 — "
            "วันที่ทั้ง intraday range (high-low) และ volume หดตัวพร้อมกันใน 5-day window "
            "ชี้ถึง compression ก่อน directional breakout. คาด ER ต่ำ (distinct จาก zoo)."
        ),
        "hypothesis": (
            "Stocks that exhibit simultaneous contraction in intraday price range "
            "(high minus low) and declining trading volume over a 5-day window "
            "indicate latent momentum reversal. The compression of both metrics "
            "below their 5-day moving averages precedes directional breaks — "
            "compressed volatility with reduced participation reflects accumulation "
            "or distribution phases that resolve into a trend. Count the number "
            "of days within the last 5 where both conditions hold, as a persistence "
            "score of the compression regime."
        ),
    },
    "💧 Liquidity-drought + oversold": {
        "description": (
            "สมมติฐาน: เมื่อ volume ต่ำกว่า SMA(20) ติดต่อกัน และ close ทำ multi-day low "
            "พร้อมกัน → sellers exhausted → short-term bounce. ทดสอบว่า factor agent "
            "สร้าง expression ที่ใช้ COUNT + TS_MIN ได้ตรง intent ไหม."
        ),
        "hypothesis": (
            "In a liquidity drought, stocks trading at multi-day lows with volume "
            "persistently below their monthly average tend to mean-revert within "
            "a week. The key signal is the co-occurrence of $close reaching its "
            "10-day minimum AND $volume being below its 20-day simple moving "
            "average — this reflects sellers exhausting their inventory into "
            "thin markets, a condition that often precedes a technical bounce. "
            "Factors should reward stocks where this compound condition holds "
            "in the most recent sessions."
        ),
    },
    "📉 Overnight-gap fade after range expansion": {
        "description": (
            "Gap-fill mean reversion หลัง range expansion: เมื่อ today's range สูงกว่า "
            "20-day average มาก และมี overnight gap ใหญ่ → gap มีแนวโน้มปิด. "
            "ทดสอบว่า LLM เลือก DELTA / DELAY ถูกไหม."
        ),
        "hypothesis": (
            "After days of abnormal range expansion — where today's high-minus-low "
            "exceeds the 20-day average range — overnight gaps (today's open versus "
            "yesterday's close) tend to fade during the subsequent session. The "
            "mechanism is forced liquidation overshoot followed by dealer "
            "rebalancing. A predictive factor should be negative when the "
            "normalized gap is large AND range expansion has been persistent, "
            "to capture the expected mean reversion of the gap."
        ),
    },
}


# =============================================================================
# Initialise default state
# =============================================================================

if "hypothesis_text" not in st.session_state:
    _first = next(iter(EXAMPLES.values()))
    st.session_state["hypothesis_text"] = _first["hypothesis"]
    st.session_state["zoo_text"] = "\n".join(DEFAULT_ALPHA_ZOO)


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div class="qs-sidebar-brand">'
        '<h2>🧪 AlphaAgent Miner</h2>'
        '<p>Tang et al. · KDD &#39;25</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qs-section">🔑 Authentication</div>', unsafe_allow_html=True)
    secret_key = load_secret_key()
    if secret_key:
        api_key = secret_key
        st.success("✅ Loaded from secrets", icon="🔒")
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            label_visibility="collapsed",
        )

    st.markdown('<div class="qs-section">🧠 Factor Agent LLM</div>', unsafe_allow_html=True)
    llm_model = st.selectbox(
        "LLM",
        options=["gpt-5.4", "gpt-4.1", "gpt-4o"],
        index=0,
        label_visibility="collapsed",
        help=(
            "LLM ใช้ทั้ง factor generation และ alignment judging. "
            "Paper ใช้ GPT-3.5 / GPT-4 / DeepSeek-R1 — frontier = ดีขึ้น."
        ),
    )

    st.markdown('<div class="qs-section">🔢 Candidates</div>', unsafe_allow_html=True)
    n_candidates = st.slider(
        "Number of factors to mine",
        min_value=2,
        max_value=8,
        value=5,
        step=1,
        help="Paper generates a group of implementations per hypothesis then filters (Sec 3.3).",
    )

    st.markdown('<div class="qs-section">⚖️ ER Weights (Eq. 8)</div>', unsafe_allow_html=True)
    beta1 = st.slider(
        "β₁ · Originality penalty",
        0.0, 2.0, 1.0, 0.1,
        help=(
            "Weight on S(f) — AST similarity to existing zoo. "
            "Higher = punish structural duplication harder."
        ),
    )
    beta2 = st.slider(
        "β₂ · Alignment weight",
        0.0, 2.0, 1.0, 0.1,
        help="Weight on (1 - C) — penalty for description↔expression mismatch.",
    )
    beta3 = st.slider(
        "β₃ · Complexity cost",
        0.0, 2.0, 0.5, 0.1,
        help="Weight on log(1+|F_f|) — feature-count parsimony penalty.",
    )

    st.markdown('<div class="qs-section">📋 Example Hypotheses</div>', unsafe_allow_html=True)
    example_name = st.selectbox(
        "Example",
        options=list(EXAMPLES.keys()),
        index=0,
        label_visibility="collapsed",
        key="example_select",
    )
    st.caption(EXAMPLES[example_name]["description"])
    if st.button("📥 Load hypothesis", use_container_width=True, type="primary"):
        st.session_state["hypothesis_text"] = EXAMPLES[example_name]["hypothesis"]
        st.session_state.pop("result", None)
        st.rerun()

    st.markdown('<div class="qs-section">⚙️ Actions</div>', unsafe_allow_html=True)
    if st.button("🔄 Reset zoo", use_container_width=True):
        st.session_state["zoo_text"] = "\n".join(DEFAULT_ALPHA_ZOO)
        st.rerun()
    if st.button("🧹 Clear all", use_container_width=True):
        st.session_state["hypothesis_text"] = ""
        st.session_state["zoo_text"] = ""
        st.session_state.pop("result", None)
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("📄 arXiv:2502.16789v2 · KDD '25")
    st.caption("ER = β₁·S + β₂·(1−C) + β₃·log(1+|F_f|)")


# =============================================================================
# Hero
# =============================================================================

st.markdown(
    '<div class="qs-hero">'
    '<h1>🧪 AlphaAgent Miner</h1>'
    '<div class="tagline">Hypothesis · Factor Agent · AST Regularizer</div>'
    '<div class="paper-ref">Tang et al. · arXiv:2502.16789v2 · KDD 2025</div>'
    '</div>',
    unsafe_allow_html=True,
)


# =============================================================================
# Landing
# =============================================================================

if not api_key:
    st.info("👈 ใส่ OpenAI API Key ที่ sidebar เพื่อเริ่ม mine alpha factors")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="qs-feature"><div class="icon">💡</div>'
            '<h3>HYPOTHESIS</h3><p>Describe a suspected market inefficiency in '
            'plain English — "range-volume compression precedes breakouts"</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="qs-feature"><div class="icon">🧪</div>'
            '<h3>FACTOR AGENT</h3><p>LLM generates N candidate formulas using the '
            'paper\'s operator library (TS_MAX, COUNT, DELTA…) on $high/$low/$volume</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="qs-feature"><div class="icon">⚖️</div>'
            '<h3>REGULARIZE</h3><p>AST-based originality S · LLM-judged alignment C · '
            'complexity → ER score · rank ascending (lower = better)</p></div>',
            unsafe_allow_html=True,
        )
    st.stop()


# =============================================================================
# Inputs
# =============================================================================

st.markdown(
    "Paste a market hypothesis — the **factor agent** will synthesize candidate "
    "formulas using the operator library, then the **eval agent** scores each on "
    "originality (vs zoo), alignment (h↔d↔f), and complexity. Lower ER = better."
)

st.markdown(
    '<div class="qs-input-label hyp">◀  MARKET HYPOTHESIS  (h)</div>',
    unsafe_allow_html=True,
)
hypothesis_text = st.text_area(
    "Hypothesis",
    height=180,
    label_visibility="collapsed",
    placeholder=(
        "E.g. 'Stocks with simultaneous contraction in intraday range and declining "
        "volume over 5 days indicate latent momentum reversal...'"
    ),
    key="hypothesis_text",
)

with st.expander("🧰 Alpha zoo Z · existing factors to measure originality against", expanded=False):
    st.caption(
        "One expression per line. Factor agent avoids structural duplication with these. "
        "Default = 8 textbook alphas (momentum, reversal, RSI, vol, volume, etc.). "
        "Click *Reset zoo* in sidebar to restore."
    )
    zoo_text = st.text_area(
        "Alpha zoo",
        height=200,
        label_visibility="collapsed",
        key="zoo_text",
        help="One alpha expression per line. Uses operator library syntax.",
    )

with st.expander("📖 Operator library · what the factor agent is allowed to use"):
    st.code(OPERATOR_LIBRARY.strip(), language="text")

st.markdown("<br>", unsafe_allow_html=True)

col_btn, _ = st.columns([1, 4])
with col_btn:
    analyze = st.button(
        "🧪 Mine alphas",
        type="primary",
        use_container_width=True,
        disabled=not hypothesis_text.strip(),
    )


# =============================================================================
# Pipeline
# =============================================================================

if analyze:
    zoo_list = [ln.strip() for ln in (zoo_text or "").splitlines() if ln.strip()]
    try:
        llm = ChatOpenAI(model=llm_model, api_key=api_key, temperature=0.7)

        with st.status("🧪 Running AlphaAgent factor pipeline...", expanded=True) as status:
            def progress(msg: str) -> None:
                st.write(msg)

            result = mine_alphas(
                hypothesis=hypothesis_text,
                zoo=zoo_list,
                llm=llm,
                n_candidates=n_candidates,
                beta1=beta1,
                beta2=beta2,
                beta3=beta3,
                progress_cb=progress,
            )

            if result["winner"]:
                st.write(f"🏆 **Winner ER = {result['winner']['ER']:.3f}** · {result['winner']['name']}")
            else:
                st.write("⚠️ No candidate passed parsing — see breakdown tab")
            status.update(label="✅ Mining complete", state="complete", expanded=False)

        st.session_state["result"] = result
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")


# =============================================================================
# Results
# =============================================================================

result: dict | None = st.session_state.get("result")

if result:
    winner = result.get("winner")
    weights = result["weights"]

    if winner:
        er = winner["ER"]
        label, interp = interpret_er(er)
        if er < 0.55:
            score_color = "var(--qs-profit)"
        elif er < 0.90:
            score_color = "var(--qs-primary)"
        elif er < 1.40:
            score_color = "var(--qs-warning)"
        else:
            score_color = "var(--qs-loss)"

        st.markdown(
            f'<div class="qs-mt-card">'
            f'<div class="qs-mt-label">WINNER ER SCORE</div>'
            f'<div class="qs-mt-score" style="color: {score_color};">{er:.3f}</div>'
            f'<div class="qs-mt-label" style="margin-top: 0.5rem;">{label}</div>'
            f'<div class="qs-mt-interp">{interp}</div>'
            f'<div class="qs-winner-expr">{winner["expression"]}</div>'
            f'<div class="qs-stat-row">'
            f'<div class="qs-stat good">S (originality) <strong>{winner["S"]:.3f}</strong></div>'
            f'<div class="qs-stat good">C (alignment) <strong>{winner["C"]:.3f}</strong></div>'
            f'<div class="qs-stat warn">SL (nodes) <strong>{winner["SL"]}</strong></div>'
            f'<div class="qs-stat warn">PC (params) <strong>{winner["PC"]}</strong></div>'
            f'<div class="qs-stat warn">|F_f| <strong>{winner["F_count"]}</strong></div>'
            f'<div class="qs-stat">β₁/β₂/β₃ <strong>'
            f'{weights["beta1"]:.1f}/{weights["beta2"]:.1f}/{weights["beta3"]:.1f}</strong></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"**{winner['name']}** — {winner['description']}")
    else:
        st.warning(
            "⚠️ No candidate parsed successfully. The factor agent likely used "
            "operators outside the library, or window parameters weren't integer "
            "literals. Check the breakdown tab for the raw expressions."
        )

    tab1, tab2, tab3 = st.tabs([
        "📊 Candidate ranking",
        "🌳 Winner's AST",
        "🔥 Originality heatmap",
    ])

    # --- Tab 1: ranking table ------------------------------------------------
    with tab1:
        st.caption(
            "Ranked ascending by ER (lower = better). Columns: "
            "**S** = AST similarity to closest zoo entry · **C** = hypothesis/description/expression alignment · "
            "**|F_f|** = raw features used · **ER** = β₁·S + β₂·(1−C) + β₃·log(1+|F_f|)"
        )
        rows_view = []
        for r in result["candidates"]:
            if r["error"]:
                rows_view.append({
                    "#": r["rank"],
                    "Name": r["name"],
                    "S": "—",
                    "C": "—",
                    "|F_f|": "—",
                    "ER": "PARSE ERR",
                    "Expression": r["expression"],
                })
            else:
                rows_view.append({
                    "#": r["rank"],
                    "Name": r["name"],
                    "S": round(r["S"], 3),
                    "C": round(r["C"], 3),
                    "|F_f|": r["F_count"],
                    "ER": round(r["ER"], 3),
                    "Expression": r["expression"],
                })
        st.dataframe(rows_view, use_container_width=True, hide_index=True)

        st.markdown("#### Score decomposition")
        stacked_rows = [r for r in result["candidates"] if r["error"] is None]
        if stacked_rows:
            names = [f"#{r['rank']} {r['name']}" for r in stacked_rows]
            s_vals = [r["S"] * weights["beta1"] for r in stacked_rows]
            c_vals = [(1 - r["C"]) * weights["beta2"] for r in stacked_rows]
            k_vals = [r["complexity_term"] * weights["beta3"] for r in stacked_rows]
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(name="β₁·S (originality)", x=names, y=s_vals, marker_color="#FF5252"))
            fig_bar.add_trace(go.Bar(name="β₂·(1−C) (misalignment)", x=names, y=c_vals, marker_color="#FFB74D"))
            fig_bar.add_trace(go.Bar(name="β₃·log(1+|F_f|) (complexity)", x=names, y=k_vals, marker_color="#69F0AE"))
            fig_bar.update_layout(
                barmode="stack",
                height=380,
                paper_bgcolor="#121212",
                plot_bgcolor="#121212",
                font=dict(family="Inter", color="rgba(255,255,255,0.87)", size=11),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(tickangle=-20, tickfont=dict(size=10)),
                yaxis=dict(title="ER contribution", gridcolor="rgba(255,255,255,0.08)"),
                margin=dict(l=20, r=20, t=40, b=80),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with st.expander("🔍 Per-candidate details (rationale + alignment reasoning)"):
            for r in result["candidates"]:
                head = f"**#{r['rank']} · {r['name']}**"
                if r["error"]:
                    st.markdown(f"{head} — ❌ parse error: `{r['error']}`")
                    st.code(r["expression"])
                    continue
                st.markdown(f"{head} — ER = **{r['ER']:.3f}**")
                st.markdown(f"- description: _{r['description']}_")
                st.markdown(f"- rationale (why distinct): _{r['rationale']}_")
                st.markdown(f"- alignment reasoning: _{r['alignment_reason']}_")
                st.code(r["expression"])
                st.markdown("---")

    # --- Tab 2: winner AST ---------------------------------------------------
    with tab2:
        if not winner:
            st.info("No parseable winner to visualise.")
        else:
            st.caption(
                "AST of the winning expression. Indentation shows parent → child relationships. "
                "Tree structure drives the originality score S(f) against the zoo."
            )
            try:
                w_ast = parse_expression(winner["expression"])

                def _ast_lines(node: ast.AST, indent: int = 0) -> list[str]:
                    tag = "◆" if isinstance(node, (ast.Name, ast.Constant)) else "●"
                    lines = [f"{'   ' * indent}{tag} {_node_label(node)}"]
                    for ch in ast.iter_child_nodes(node):
                        lines.extend(_ast_lines(ch, indent + 1))
                    return lines

                tree_str = "\n".join(_ast_lines(w_ast))
                st.code(tree_str, language="text")

                sig = tree_signature(w_ast)
                st.markdown(
                    f"- **Symbolic length (SL)**: {winner['SL']} nodes  \n"
                    f"- **Parameter count (PC)**: {winner['PC']} numeric constants  \n"
                    f"- **Distinct raw features |F_f|**: {winner['F_count']}  \n"
                    f"- **AST signature**: `{sig[:140]}{'...' if len(sig) > 140 else ''}`"
                )
                st.caption("◆ = leaf (raw feature / constant) · ● = internal node (operator / arithmetic / comparison)")
            except Exception as exc:
                st.error(f"Could not render AST: {exc}")

    # --- Tab 3: originality heatmap -----------------------------------------
    with tab3:
        st.caption(
            "Heatmap: rows = candidate factors · columns = alpha zoo entries · "
            "cell value = |largest common subtree(candidate, zoo_j)| / |candidate|. "
            "Dark = structurally original · bright = derivative."
        )
        parseable = [r for r in result["candidates"] if r["error"] is None]
        if not parseable or not result["zoo"]:
            st.info("Need parseable candidates and a non-empty zoo to render heatmap.")
        else:
            cand_asts: list[tuple[str, ast.AST, int]] = []
            for r in parseable:
                try:
                    a = parse_expression(r["expression"])
                    cand_asts.append((f"#{r['rank']} {r['name']}", a, subtree_size(a)))
                except Exception:
                    continue

            zoo_asts_parsed = [parse_expression(z) for z in result["zoo"]]

            z_matrix: list[list[float]] = []
            for (_, a, a_sz) in cand_asts:
                row = []
                for z_ast in zoo_asts_parsed:
                    m = largest_common_subtree_size(a, z_ast)
                    row.append(m / a_sz if a_sz else 0.0)
                z_matrix.append(row)

            fig_heat = go.Figure(data=go.Heatmap(
                z=z_matrix,
                x=[f"zoo[{i}]" for i in range(len(zoo_asts_parsed))],
                y=[name for name, _, _ in cand_asts],
                colorscale=[
                    [0.0, "#121212"],
                    [0.3, "#1D1D1D"],
                    [0.6, "#FFB74D"],
                    [0.85, "#FF5252"],
                    [1.0, "#CF6679"],
                ],
                zmin=0, zmax=1,
                hovertemplate="candidate: %{y}<br>zoo: %{x}<br>similarity: %{z:.3f}<extra></extra>",
                colorbar=dict(
                    title=dict(text="sim", font=dict(color="rgba(255,255,255,0.87)")),
                    tickfont=dict(color="rgba(255,255,255,0.87)"),
                ),
            ))
            fig_heat.update_layout(
                height=max(300, 34 * len(cand_asts) + 200),
                paper_bgcolor="#121212",
                plot_bgcolor="#121212",
                font=dict(family="Inter", color="rgba(255,255,255,0.87)", size=11),
                xaxis=dict(tickangle=-30, tickfont=dict(size=10)),
                yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
                margin=dict(l=20, r=20, t=20, b=80),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            st.markdown("##### Zoo reference")
            for i, z in enumerate(result["zoo"]):
                st.markdown(f"- `zoo[{i}]` · `{z}`")

    st.caption(
        "📘 Tang et al. (2025) · ER = β₁·S(f) + β₂·(1 − C(h,d,f)) + β₃·log(1 + |F_f|) · "
        "scope: factor-agent + eval-lite (no backtest / no multi-round evolution)"
    )


