# 🧪 AlphaAgent Miner

A Streamlit tool that reproduces the **factor agent + eval-lite** portion of

> **AlphaAgent: LLM-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay**
> Tang, Chen, Yang, Mai, Zheng, Wang, Chen, Lin — KDD '25 · [arXiv:2502.16789v2](https://arxiv.org/abs/2502.16789)

Paste a **market hypothesis** in plain English, and the LLM generates candidate alpha factor expressions over the paper's operator library, then scores each on the three regularizers that the paper's ablation shows lifts hit-ratio by **+81%** (Figure 6):

1. **Originality** `S(f)` — AST subtree similarity to an existing alpha zoo (Eq. 5–6)
2. **Alignment** `C(h, d, f)` — LLM-judged consistency between hypothesis ↔ description ↔ expression (Eq. 7)
3. **Complexity** — distinct raw-feature count penalty

Ranked ascending by composite score

```
ER(f, h) = β₁·S(f) + β₂·(1 − C(h,d,f)) + β₃·log(1 + |F_f|)     ← lower = better  (Eq. 8)
```

This is **NOT** a paper-summarizer chatbot — the goal is to generate alpha factor candidates you could in principle backtest, not to explain the paper.

---

## What the app does

| Step | Mechanism |
|---|---|
| **1. Factor agent** | One LLM call with structured output (`FactorProposal`) emits N candidate factors `{name, description d, expression f, rationale}` using ONLY the operator library (`TS_MAX`, `TS_MIN`, `SMA`, `STD`, `COUNT`, `DELAY`, `DELTA`, `CORR`, `TS_RANK`, `RANK`, arithmetic/logic) on raw features `$open/$high/$low/$close/$volume`. |
| **2. AST parse** | Each expression is sanitized (`$foo → foo`) and parsed via Python's `ast.parse(mode="eval")`. Un-parseable candidates are flagged and ranked last. |
| **3. Originality S(f)** | Walk the AST; build a signature-size map keyed by structural shape (constants bucketed, so `SMA($close, 5)` ≡ `SMA($close, 10)`). Largest structurally-matching subtree vs each zoo entry, normalized by the candidate's own size → `S ∈ [0, 1]`. |
| **4. Alignment C(h, d, f)** | Second LLM call with strict-judge prompt emits `c1(h, d)`, `c2(d, f)` ∈ [0, 1] + reason. Combined as `C = α·c1 + (1−α)·c2`, α = 0.5. |
| **5. Complexity** | `|F_f|` = count of distinct `$`-features referenced. `log(1 + \|F_f\|)` penalizes feature-greedy expressions. |
| **6. Rank** | Sort ascending by `ER`. Winner surfaced with big headline number + AST tree. |

## What's in scope vs out of scope

✅ **In scope** — everything in Section 3.2 + 3.3 that's purely textual/structural: factor generation, originality via AST similarity, alignment judging, complexity regularization, ranking.

⚠️ **Out of scope** (scope-trimmed for single-page demo):
- No backtesting (paper uses **Qlib** + LightGBM for CSI 500 / S&P 500 daily OHLCV, 2021–2024).
- No multi-round evolution / self-reflection feedback loop (paper runs 5 rounds per trial × 20 trials).
- No knowledge base of successful/failed cases to avoid past pitfalls.

These would require real market data + a backtesting harness — a natural extension path (see below).

---

## Quick start

Requires **Python 3.10+** (LangChain v1 will not install on 3.9).

```bash
# Create venv (use anaconda python3.13 if your system python is 3.9)
/opt/anaconda3/bin/python3.13 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# Run
./venv/bin/streamlit run app.py
```

The app opens at `http://localhost:8501`. Paste your OpenAI API key in the sidebar (or use one of the two other resolution paths below), load one of the three example hypotheses, click **Mine alphas**.

### OpenAI API key resolution

The app resolves `OPENAI_API_KEY` in this order:

| Priority | Source | When to use |
|---|---|---|
| 1 | `.streamlit/secrets.toml` (local) OR Streamlit Cloud **Secrets UI** | Local dev · public Streamlit Cloud deploy |
| 2 | Environment variable `OPENAI_API_KEY` | Docker / self-hosted / CI |
| 3 | Sidebar text input | First run / demo without any prior config |

Copy `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml` for local dev. The file is `.gitignore`'d.

---

## Project structure

```
alphaagent-miner/
├── app.py                     # Streamlit UI · QuantSeras dark+green · 3 demo hypotheses
├── alphaagent_pipeline.py     # Pure pipeline · Pydantic structured output · AST scoring
├── requirements.txt
├── README.md
├── CLAUDE.md                  # Per-project conventions for Claude agents
├── .gitignore                 # Excludes venv, secrets, papers/
└── .streamlit/
    ├── config.toml            # Dark theme tokens
    └── secrets.toml.example   # Template for local dev
```

The split mirrors the reference build at [nutdnuy/paper_to_LLM_App](https://github.com/nutdnuy/paper_to_LLM_App): `app.py` owns Streamlit + CSS + examples; `alphaagent_pipeline.py` is **pure functions** with no Streamlit imports and can be unit-tested or reused from a notebook.

---

## Extension paths

- **Backtest integration** — plug `winner["expression"]` into Qlib or a custom OHLCV evaluator. Paper uses IC / ICIR / AR / IR / MDD. Feed metrics back into a revised hypothesis for the next round.
- **Multi-round evolution** — add a "refine" button that feeds the eval agent's critique back into a second factor-agent call with the previous expression as context.
- **Alpha zoo growth** — auto-append winners with ER < 0.55 to a persistent zoo file. Over time the originality bar rises organically.
- **Richer operator library** — add conditional ops (`WHERE`, `MAX(x, y)`, cross-sectional neutralization). Ensure CPython `ast` can still parse — keep using `$` prefix and integer literals for windows.
- **Alternate base LLM** — swap `ChatOpenAI` for `langchain-anthropic` / `langchain-google-genai`. Paper shows DeepSeek-R1 beats GPT-3.5-turbo on this task.

---

## Deploy to Streamlit Cloud

1. Push to GitHub (public or private).
2. https://share.streamlit.io → **New app** → select the repo, branch `master`, entry point `app.py`.
3. In the app's settings → **Secrets**, paste:

```toml
OPENAI_API_KEY = "sk-proj-..."
```

4. (Optional) Disable public key pre-fill if you don't want strangers burning your quota — the sidebar input path handles that cleanly.

> GitHub Actions secrets do **not** interop with Streamlit Cloud runtime. Always use the Cloud UI for runtime secrets.

---

## Paper citation

```bibtex
@inproceedings{tang2025alphaagent,
  title     = {{AlphaAgent}: {LLM}-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay},
  author    = {Tang, Ziyi and Chen, Zechuan and Yang, Jiarui and Mai, Jiayao and Zheng, Yongsen and Wang, Keze and Chen, Jinrui and Lin, Liang},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '25)},
  year      = {2025},
  doi       = {10.1145/3711896.3736838}
}
```

Original authors' code: https://github.com/RndmVariableQ/AlphaAgent

---

## License

MIT · see `LICENSE` (if absent, the repo-level default applies). Paper © 2025 the authors; not redistributed here.
