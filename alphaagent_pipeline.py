"""AlphaAgent factor-agent + eval-agent pipeline — reproduces Tang et al. (2025).

"AlphaAgent: LLM-Driven Alpha Mining with Regularized Exploration to
Counteract Alpha Decay" — arXiv:2502.16789v2, KDD '25.

Pipeline:
  hypothesis h  +  alpha zoo Z  (existing factors)
    -> LLM F_θ generates N candidate factors {(name, description d, expression f)}
    -> parse f to AST via Python ast module (sanitized)
    -> Originality  S(f) = max_{φ∈Z} |largest_common_subtree(f, φ)| / |f|        (Eq. 5–6)
    -> Alignment    C(h,d,f) = α·c1(h,d) + (1-α)·c2(d,f)   via LLM judge           (Eq. 7)
    -> Complexity   log(1 + |F_f|)   (count of distinct raw features used)
    -> ER(f, h) = β1·S + β2·(1 - C) + β3·log(1 + |F_f|)                           (Eq. 8)
       lower ER = better (more original, well-aligned, parsimonious)

Scope trim vs paper: factor-agent + eval-lite. Skips backtesting (needs price
data + Qlib) and multi-round evolution. Single generation, rank by ER.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Iterator

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Operator library (Section 3.2.1 of paper) — raw features + canonical ops
# ---------------------------------------------------------------------------

RAW_FEATURES: set[str] = {"open", "high", "low", "close", "volume", "vwap", "returns"}

OPERATOR_LIBRARY = """
## Raw features (leaf nodes — always prefix with $)
  $open  $high  $low  $close  $volume   (and $vwap, $returns if needed)

## Time-series operators   (w = positive integer window length)
  TS_MAX(x, w)       rolling max over last w bars
  TS_MIN(x, w)       rolling min
  TS_MEAN(x, w)      rolling mean
  SMA(x, w)          alias of TS_MEAN
  STD(x, w)          rolling standard deviation
  SUM(x, w)          rolling sum
  DELAY(x, w)        value w bars ago (lag)
  DELTA(x, w)        x − DELAY(x, w)
  TS_RANK(x, w)      rolling ordinal rank of current value within last w bars
  CORR(x, y, w)      rolling Pearson correlation of x and y over w bars
  COUNT(cond, w)     count of bars in last w where boolean cond is True

## Cross-sectional
  RANK(x)            today's percentile rank across the universe  ∈ [0, 1]

## Arithmetic / logic
  +  -  *  /  ( )                        numeric
  >  <  >=  <=  ==  !=                   comparison (returns boolean series)
  &  |  ~                                logical AND / OR / NOT on booleans
  ABS(x)                                 absolute value
  MAX(x, y) / MIN(x, y)                  element-wise (two-arg)  NOTE: distinct from TS_MAX/TS_MIN

## Rules
- All expressions are pointwise on a (stock, day) grid.
- Window w MUST be a positive integer literal (not a field).
- Do NOT invent operators outside this library.
- Prefer short expressions (≤ 10 nodes) over deeply nested ones.
"""


# ---------------------------------------------------------------------------
# Default alpha zoo — compact textbook alphas used for originality scoring
# ---------------------------------------------------------------------------

DEFAULT_ALPHA_ZOO: list[str] = [
    # Classical momentum (10d)
    "($close - DELAY($close, 10)) / DELAY($close, 10)",
    # Short-term reversal (1d)
    "-1 * ($close - DELAY($close, 1)) / DELAY($close, 1)",
    # RSI-style up/down ratio (14d)
    "SMA(MAX($close - DELAY($close, 1), 0), 14) / SMA(ABS($close - DELAY($close, 1)), 14)",
    # Realized volatility (20d)
    "STD($close, 20) / SMA($close, 20)",
    # Volume-weighted price pressure
    "TS_RANK($volume, 10) * TS_RANK($close - $open, 10)",
    # Price-channel breakout (Alpha#4-like)
    "TS_RANK(TS_MIN($low, 9), 9)",
    # Open-volume negative correlation (Alpha#6-like)
    "-1 * CORR($open, $volume, 10)",
    # Range expansion
    "($high - $low) / DELAY($close, 1)",
]


# ---------------------------------------------------------------------------
# Factor-agent LLM prompt
# ---------------------------------------------------------------------------

FACTOR_AGENT_PROMPT = """You are the factor agent of AlphaAgent (Tang et al., KDD '25). \
Your job: turn a market hypothesis into candidate alpha factor expressions that (a) \
capture the hypothesized inefficiency, (b) are ORIGINAL versus the existing alpha zoo, \
and (c) are PARSIMONIOUS (short AST, few parameters).

OPERATOR LIBRARY (this is the ONLY vocabulary you may use):
{operator_library}

EXISTING ALPHA ZOO (avoid structural duplication with these):
{zoo_str}

HYPOTHESIS (h):
{hypothesis}

TASK — generate {n} distinct candidate factors. For each:
- name:        3–6 words, snake_case, descriptive
- description: 1–2 sentences explaining the logic in plain English. MUST reference
               the specific market mechanism from the hypothesis.
- expression:  a single-line formula using ONLY the operator library above.
               Use $-prefixed raw features. Integer window params only.
               Keep AST size ≤ 15 nodes when possible.
- rationale:   1 sentence on WHY this differs structurally from the zoo.

Diversity requirement:
- Each candidate must explore a DIFFERENT structural pattern (e.g. do not submit
  two variants that differ only in window length).
- Prefer expressions that compose operators in novel ways rather than replicating
  RSI / momentum / z-score templates.

Return structured output matching the schema.
"""


# ---------------------------------------------------------------------------
# Structured output models
# ---------------------------------------------------------------------------

class FactorCandidate(BaseModel):
    name: str = Field(description="Short snake_case name for the factor.")
    description: str = Field(
        description="1–2 sentence plain-English explanation of the factor's logic."
    )
    expression: str = Field(
        description=(
            "Single-line factor formula using the operator library. "
            "Raw features prefixed with $. Example: "
            "COUNT((($high - $low) < TS_MEAN($high - $low, 5)) & "
            "($volume < TS_MEAN($volume, 5)), 5)"
        )
    )
    rationale: str = Field(
        description="1 sentence on why this expression is structurally distinct from the zoo."
    )


class FactorProposal(BaseModel):
    candidates: list[FactorCandidate]


class AlignmentScore(BaseModel):
    c1_h_d: float = Field(
        description=(
            "Score in [0, 1]: does the factor description d correctly implement the "
            "market hypothesis h? 1 = perfect semantic match, 0 = unrelated."
        )
    )
    c2_d_f: float = Field(
        description=(
            "Score in [0, 1]: does the factor expression f faithfully realize the "
            "description d? 1 = expression fully captures description, 0 = mismatch."
        )
    )
    reason: str = Field(
        description="1–2 sentences explaining the scores (cite specific mismatches)."
    )


ALIGNMENT_JUDGE_PROMPT = """You are the consistency scorer from AlphaAgent Eq. 7. \
Rate how well a factor description and expression align with a market hypothesis.

HYPOTHESIS h:
{hypothesis}

DESCRIPTION d:
{description}

EXPRESSION f:
{expression}

Return two scores in [0, 1]:
  c1(h, d) — description matches hypothesis semantically
  c2(d, f) — expression faithfully implements the description
Plus a brief reason.

Be strict. If the expression references features (e.g. $volume) that the
description doesn't mention, or uses an operator pattern (e.g. correlation)
that the description doesn't invoke, penalize c2 heavily.
"""


# ---------------------------------------------------------------------------
# AST utilities — parse, walk, size, similarity
# ---------------------------------------------------------------------------

_DOLLAR_FIELD = re.compile(r"\$(\w+)")


class ParseError(ValueError):
    pass


def sanitize_expression(expr: str) -> str:
    """Rewrite `$foo` to `foo` so CPython's ast.parse accepts the expression."""
    return _DOLLAR_FIELD.sub(r"\1", expr)


def parse_expression(expr: str) -> ast.AST:
    """Parse factor expression to a Python AST. Raises ParseError on failure."""
    try:
        tree = ast.parse(sanitize_expression(expr), mode="eval")
    except SyntaxError as exc:
        raise ParseError(f"cannot parse expression: {exc.msg}") from exc
    return tree.body


def iter_subtrees(node: ast.AST) -> Iterator[ast.AST]:
    """Yield node and all descendants (DFS)."""
    yield node
    for child in ast.iter_child_nodes(node):
        yield from iter_subtrees(child)


def subtree_size(node: ast.AST) -> int:
    """Number of AST nodes in subtree rooted at node."""
    return sum(1 for _ in iter_subtrees(node))


def tree_signature(node: ast.AST) -> str:
    """Canonical string signature for structural matching.

    Numeric constants are bucketed (not distinguished by value) so that
    SMA($close, 5) and SMA($close, 10) are considered structurally equal —
    matching the paper's intent of penalizing *shape* duplication, not
    window-length duplication.
    """
    if isinstance(node, ast.Expression):
        return tree_signature(node.body)
    if isinstance(node, ast.Call):
        fname = _call_name(node)
        args = ",".join(tree_signature(a) for a in node.args)
        return f"{fname}({args})"
    if isinstance(node, ast.BinOp):
        return f"({tree_signature(node.left)}{type(node.op).__name__}{tree_signature(node.right)})"
    if isinstance(node, ast.UnaryOp):
        return f"({type(node.op).__name__}{tree_signature(node.operand)})"
    if isinstance(node, ast.Compare):
        ops = ",".join(type(o).__name__ for o in node.ops)
        comps = ",".join(tree_signature(c) for c in node.comparators)
        return f"Cmp[{ops}]({tree_signature(node.left)},{comps})"
    if isinstance(node, ast.BoolOp):
        return f"Bool{type(node.op).__name__}({','.join(tree_signature(v) for v in node.values)})"
    if isinstance(node, ast.Name):
        # lowercase so $Close vs $close don't diverge
        return f"Name({node.id.lower()})"
    if isinstance(node, ast.Constant):
        return "Const(_)"
    return type(node).__name__


def _call_name(node: ast.Call) -> str:
    """Function name for a Call node. Falls back to repr for attribute calls."""
    if isinstance(node.func, ast.Name):
        return node.func.id.upper()
    try:
        return ast.unparse(node.func)
    except Exception:
        return "CALL"


def largest_common_subtree_size(a: ast.AST, b: ast.AST) -> int:
    """Size of the largest structurally-isomorphic subtree shared by a and b.

    Approximation: build signature→max-size map over all subtrees of `a`, then
    scan `b` and take the max match. Captures the paper's s(f_i, f_j) up to
    structural equivalence; faster than the exact O(n·m) subtree isomorphism.
    """
    a_subs: dict[str, int] = {}
    for s in iter_subtrees(a):
        sig = tree_signature(s)
        sz = subtree_size(s)
        if sz > a_subs.get(sig, 0):
            a_subs[sig] = sz

    best = 0
    for s in iter_subtrees(b):
        sig = tree_signature(s)
        if sig in a_subs:
            best = max(best, a_subs[sig])
    return best


def originality_score(factor_ast: ast.AST, zoo_asts: list[ast.AST]) -> tuple[float, int]:
    """S(f) in [0, 1]. Higher = more structurally redundant with zoo (WORSE).

    Returns (S, idx_of_closest_zoo_entry). Paper Eq. 6.
    """
    f_size = subtree_size(factor_ast)
    if f_size == 0 or not zoo_asts:
        return 0.0, -1

    best_ratio = 0.0
    best_idx = -1
    for i, z in enumerate(zoo_asts):
        m = largest_common_subtree_size(factor_ast, z)
        ratio = m / f_size
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i
    return min(best_ratio, 1.0), best_idx


def count_raw_features(node: ast.AST) -> int:
    """|F_f| — number of DISTINCT raw features the expression references."""
    features: set[str] = set()
    for s in iter_subtrees(node):
        if isinstance(s, ast.Name) and s.id.lower() in RAW_FEATURES:
            features.add(s.id.lower())
    return len(features)


def symbolic_length(node: ast.AST) -> int:
    """SL(f) — total AST nodes."""
    return subtree_size(node)


def parameter_count(node: ast.AST) -> int:
    """PC(f) — count of numeric constants (window sizes, thresholds)."""
    return sum(
        1
        for s in iter_subtrees(node)
        if isinstance(s, ast.Constant) and isinstance(s.value, (int, float))
    )


# ---------------------------------------------------------------------------
# Factor agent — generate candidates
# ---------------------------------------------------------------------------

def generate_factors(
    hypothesis: str,
    zoo: list[str],
    llm: ChatOpenAI,
    n_candidates: int = 5,
) -> list[FactorCandidate]:
    """Factor Agent (Section 3.3) — one LLM call, structured output, N candidates."""
    if not hypothesis.strip():
        return []

    zoo_str = "\n".join(f"  [{i}] {z}" for i, z in enumerate(zoo)) if zoo else "  (empty)"
    prompt = FACTOR_AGENT_PROMPT.format(
        operator_library=OPERATOR_LIBRARY,
        zoo_str=zoo_str,
        hypothesis=hypothesis,
        n=n_candidates,
    )
    structured = llm.with_structured_output(FactorProposal)
    result: FactorProposal = structured.invoke(
        [
            {"role": "system", "content": "You are a rigorous quantitative researcher."},
            {"role": "user", "content": prompt},
        ]
    )
    return result.candidates[:n_candidates]


# ---------------------------------------------------------------------------
# Eval agent — alignment scoring
# ---------------------------------------------------------------------------

def score_alignment(
    hypothesis: str,
    description: str,
    expression: str,
    llm: ChatOpenAI,
) -> AlignmentScore:
    """Eval agent's alignment component (Eq. 7). Returns c1, c2, reason."""
    prompt = ALIGNMENT_JUDGE_PROMPT.format(
        hypothesis=hypothesis, description=description, expression=expression
    )
    structured = llm.with_structured_output(AlignmentScore)
    return structured.invoke(
        [
            {"role": "system", "content": "You are a strict consistency scorer."},
            {"role": "user", "content": prompt},
        ]
    )


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def mine_alphas(
    hypothesis: str,
    zoo: list[str],
    llm: ChatOpenAI,
    n_candidates: int = 5,
    beta1: float = 1.0,
    beta2: float = 1.0,
    beta3: float = 0.5,
    alpha_c: float = 0.5,
    progress_cb=None,
) -> dict:
    """Run factor agent + eval-lite. Returns dict with ranked candidates and winner.

    ER(f, h) = β1·S(f) + β2·(1 - C(h,d,f)) + β3·log(1 + |F_f|)   (lower = better)
    C = α·c1(h,d) + (1 - α)·c2(d,f)
    """
    log = progress_cb if callable(progress_cb) else (lambda *a, **k: None)

    if beta1 < 0 or beta2 < 0 or beta3 < 0:
        raise ValueError("β weights must be non-negative")
    if not 0 <= alpha_c <= 1:
        raise ValueError("alignment α must be in [0, 1]")

    log("Generating factor candidates...")
    candidates = generate_factors(hypothesis, zoo, llm, n_candidates=n_candidates)
    log(f"   → received {len(candidates)} candidates")

    # Parse zoo once. Silently skip un-parseable zoo entries.
    zoo_asts: list[ast.AST] = []
    zoo_kept: list[str] = []
    for z in zoo:
        try:
            zoo_asts.append(parse_expression(z))
            zoo_kept.append(z)
        except ParseError:
            continue

    rows: list[dict] = []
    for i, cand in enumerate(candidates, 1):
        log(f"Scoring candidate {i}/{len(candidates)}: {cand.name}")
        row = {
            "rank": None,
            "name": cand.name,
            "description": cand.description,
            "expression": cand.expression,
            "rationale": cand.rationale,
        }
        try:
            f_ast = parse_expression(cand.expression)
        except ParseError as exc:
            row.update(
                S=None, C=None, c1=None, c2=None,
                SL=None, PC=None, F_count=None,
                complexity_term=None, ER=None,
                alignment_reason=None, closest_zoo_idx=-1,
                error=str(exc),
            )
            rows.append(row)
            continue

        S, closest_idx = originality_score(f_ast, zoo_asts)
        align = score_alignment(hypothesis, cand.description, cand.expression, llm)
        C = alpha_c * align.c1_h_d + (1.0 - alpha_c) * align.c2_d_f
        SL = symbolic_length(f_ast)
        PC = parameter_count(f_ast)
        F_f = count_raw_features(f_ast)
        complexity_term = math.log(1.0 + F_f)
        ER = beta1 * S + beta2 * (1.0 - C) + beta3 * complexity_term

        row.update(
            S=float(S),
            C=float(C),
            c1=float(align.c1_h_d),
            c2=float(align.c2_d_f),
            SL=int(SL),
            PC=int(PC),
            F_count=int(F_f),
            complexity_term=float(complexity_term),
            ER=float(ER),
            alignment_reason=align.reason,
            closest_zoo_idx=int(closest_idx),
            error=None,
        )
        rows.append(row)

    # Rank ascending (lower ER = better). Un-parseable candidates go last.
    rows.sort(key=lambda r: (r["ER"] is None, r["ER"] if r["ER"] is not None else 0.0))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank

    winner = rows[0] if rows and rows[0]["ER"] is not None else None

    return {
        "hypothesis": hypothesis,
        "zoo": zoo_kept,
        "zoo_skipped": len(zoo) - len(zoo_kept),
        "candidates": rows,
        "winner": winner,
        "n_candidates": len(candidates),
        "weights": {"beta1": beta1, "beta2": beta2, "beta3": beta3, "alpha_c": alpha_c},
    }


# ---------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------

def interpret_er(er: float | None) -> tuple[str, str]:
    """Map winner ER to (label, narrative). Paper hit-ratio improvement ≈ +81%
    for factors that pass originality + alignment + complexity constraints.
    """
    if er is None:
        return (
            "⚠️ Un-scorable",
            "ไม่มี candidate ไหน parse ผ่าน — LLM อาจใช้ operator นอก library. "
            "ลองเปลี่ยน hypothesis ให้ชัดขึ้น หรือเพิ่ม temperature.",
        )
    if er < 0.55:
        return (
            "🟢 Strong candidate — ship it",
            "S ต่ำ (original), C สูง (aligned กับ hypothesis), parsimonious. "
            "Paper hit-ratio +81% เทียบกับ factor ที่ไม่ผ่าน constraints เหล่านี้.",
        )
    if er < 0.90:
        return (
            "🟡 Moderate — refine before backtest",
            "มี overlap กับ zoo หรือ alignment ยังไม่ tight. พิจารณา (1) เปลี่ยน "
            "operator pattern, (2) ลด feature, หรือ (3) rewrite description ให้ตรง expression.",
        )
    if er < 1.40:
        return (
            "🟠 Weak — likely derivative",
            "High S หรือ low C — factor นี้ใกล้ zoo มาก / implementation ไม่ตรง "
            "intent. คาดว่าจะ decay เร็วเมื่อถูก crowded.",
        )
    return (
        "🔴 Reject — over-engineered",
        "ER สูงมาก (structure ซ้ำ + alignment ต่ำ + complex). Paper แนะนำให้ "
        "regenerate พร้อม stricter complexity constraint.",
    )


# Syntactic self-check at import time (catches regressions early)
_ = parse_expression("TS_RANK($close, 10) - TS_RANK($volume, 10)")
