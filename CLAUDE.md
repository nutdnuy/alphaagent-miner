# CLAUDE.md

Per-project guidance for Claude Code (claude.ai/code) when working in this repo.

## Project

Streamlit tool ("**AlphaAgent Miner**") that **reproduces** the factor-agent + eval-lite portion of *"AlphaAgent: LLM-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay"* (Tang et al., KDD '25, arXiv:2502.16789v2). User pastes a market hypothesis, the app generates N candidate alpha factor expressions via LLM, scores each on originality (AST similarity vs zoo), alignment (LLM-judged h↔d↔f consistency), and complexity, then ranks by composite `ER` score (lower = better).

This is **NOT** a paper-reading chatbot. The goal is to surface candidate alpha factors you could in principle backtest, not to explain the paper.

Source paper lives at `../paper_to_LLM_App/papers/done/07_alphaagent.pdf` (outside this repo — not redistributed).

## Commands

```bash
# Create venv — REQUIRES Python 3.10+ (langchain v1 won't install on 3.9)
/opt/anaconda3/bin/python3.13 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# Run the app
./venv/bin/streamlit run app.py

# Smoke test (headless, auto-exit)
./venv/bin/streamlit run app.py --server.headless true --server.port 8765 &
sleep 5 && curl -sf http://localhost:8765/ > /dev/null && echo OK
pkill -f "streamlit run app.py"

# Verify pipeline imports
./venv/bin/python -c "from alphaagent_pipeline import mine_alphas, parse_expression, DEFAULT_ALPHA_ZOO; print('OK')"
```

No test suite, linter, or formatter configured. Syntax check via `python3 -m py_compile app.py alphaagent_pipeline.py`.

## Architecture

**Two-file design**:

| File | Role |
|---|---|
| `alphaagent_pipeline.py` | Pure pipeline. `generate_factors(hypothesis, zoo, llm, n) → list[FactorCandidate]` (one LLM call with `ChatOpenAI.with_structured_output(FactorProposal)`) · `parse_expression(expr) → ast.AST` (after `$foo → foo` sanitization so CPython's `ast.parse` works) · `originality_score(f_ast, zoo_asts) → (S, closest_idx)` (largest common structurally-matching subtree, size-normalized) · `score_alignment(h, d, f, llm) → AlignmentScore` (second LLM call, strict judge) · `mine_alphas(...)` composes everything and returns ranked candidates + winner. Also exports `interpret_er(score) → (label, narrative)`. **No Streamlit imports.** |
| `app.py` | Streamlit UI. Sidebar (API key, LLM model, `n_candidates`, β₁/β₂/β₃ sliders, example selectbox, Load/Reset/Clear). Main area: hypothesis textarea, collapsible alpha-zoo editor, collapsible operator-library reference. Results: big ER card + winner expression + 3 tabs (ranking table + stacked ER-decomposition bar, AST tree text, originality heatmap). QuantSeras CSS inline. |

**Runtime flow**: button click → `generate_factors` → parse zoo once → for each candidate: parse AST → compute `S, C (two sub-scores), SL, PC, |F_f|, ER` → sort ascending by ER → display.

**Key design decisions to preserve**:
- Factor generation uses **structured output** (`FactorProposal` Pydantic model via `llm.with_structured_output()`) — don't revert to parsing raw text.
- Alignment scoring also uses structured output (`AlignmentScore`) — guarantees `c1`, `c2` stay in `[0, 1]`.
- AST sanitization: `$foo → foo` so CPython's `ast.parse(..., mode="eval")` accepts. This means operator names (`TS_MAX`, `COUNT`, etc.) become `ast.Name` within `ast.Call`, which is exactly what we want for structural matching.
- `tree_signature()` buckets numeric constants (`Const(_)`) — two expressions that differ only in window length are treated as structurally equal. This matches the paper's intent of penalizing shape duplication, not window duplication.
- ER weights default: `β₁=1.0, β₂=1.0, β₃=0.5` (paper doesn't specify; tuned for reasonable balance in manual testing).
- Alignment α default: `α_c = 0.5` (paper Eq. 7).
- `n_candidates` default: 5 (paper generates "multiple candidate implementations" — Sec 3.3).
- `ChatOpenAI(temperature=0.7)` for factor generation (needs diversity). Alignment judge reuses same LLM instance — could be argued to want `temperature=0` but paper uses the same base LLM throughout.
- Results cached in `st.session_state["result"]` so tabs persist across reruns.
- Un-parseable candidates are surfaced in the ranking table with `ER = "PARSE ERR"` rather than silently dropped — keeps the LLM honest about operator-library adherence.

## Extending the tool

- **Backtest integration**: add a `backtest(expression, universe, dates) → metrics` function that shells out to Qlib or a lightweight pandas OHLCV evaluator. Surface IC / ICIR / AR / IR / MDD in a 4th results tab. Keep this in a new `alphaagent_backtest.py` — don't mutate `alphaagent_pipeline.py`.
- **Multi-round evolution**: add a `refine(winner, eval_feedback, llm) → new_candidates` function that feeds critique back into the factor agent. Plumb through the UI as a "🔄 Refine winner" button that appends to the existing ranking.
- **Persistent alpha zoo**: write winning factors with `ER < 0.55` to `alpha_zoo.json`. Load on startup. Naturally raises the originality bar over time.
- **Alternate LLM**: swap `langchain-openai` for `langchain-anthropic` / `langchain-google-genai`. Structured-output contract (Pydantic models) is backend-agnostic.

## Visual Design

App uses **QuantSeras Design System** (Material Dark + desaturated green `#69F0AE` on `#121212` base). Tokens live inline in the `CUSTOM_CSS` block in `app.py` under `--qs-*` CSS variables, and mirror `~/Documents/Obsidian Vault/visual Design System/01 - QuantSeras Design System.md`. If editing colors, read the Obsidian file first — don't invent shades. Match elevation (`--qs-surface-1` through `--qs-surface-3`) rather than using shadows.

## Gotchas

- **Python 3.9 is installed system-wide but will NOT work** — `langchain>=1.0.0` requires 3.10+. Always use `/opt/anaconda3/bin/python3.13` or equivalent.
- `.streamlit/secrets.toml` is gitignored; `.streamlit/secrets.toml.example` is the template. App falls back to sidebar text input if secrets file missing.
- `ast.parse` is strict about syntax. If the LLM emits something like `COUNT(cond, w)` where `cond` is a `Compare` node wrapped in parens, Python parses it fine. But if it emits `$close[t-1]` or `x^2`, parse will fail — expected behavior (surfaces as "PARSE ERR" in the ranking).
- `tree_signature()` intentionally lowercases identifier names so `$Close` and `$close` don't create phantom differences. But CPython `ast.Name` preserves case, so this normalization must stay.
- Heavy LLM calls (factor gen + N alignment calls per click, i.e. 1+N per click) — budget accordingly. Default `n=5` → 6 LLM calls per "Mine alphas" press.
- Plotly heatmap/bar backgrounds must be set explicitly (`paper_bgcolor`, `plot_bgcolor`) or they render white in dark theme.
- When working on AST logic, remember: Python wraps the entire expression in `ast.Expression` with `.body` as the actual tree root. The pipeline's `parse_expression()` returns `.body` directly; other helpers expect that.
