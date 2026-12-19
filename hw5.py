#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are a meticulous equity research analyst answering questions about "
    "company annual reports. Read the table headers, units, years, signs and "
    "notes before choosing values. Distinguish an amount from a percentage, "
    "a cumulative change from an annual rate, and a ratio from a share. Use "
    "only the report, do not invent figures, and carry calculations to at "
    "least four decimal places."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".
    This simple version makes one call. You may change it, e.g. ask for a
    formula and compute it with calc(formula), the provided calculator.
    """
    formula_format = """
Reply with JSON only:
{"formula": "<one arithmetic expression>", "answer": <a number>}
The formula must contain only numbers, parentheses, + - * / **, round() or
abs(). Apply every stated convention before multiplying or dividing. Give
amounts in the units of the table and percentages as numbers (12.5 means
12.5%). Do not round to fewer than 4 decimals."""
    reply = ask(
        llm,
        instructions + "\n" + formula_format,
        item["report"] + "\n\nQUESTION: " + item["question"],
    )
    parsed = parse_json(reply)
    formula = parsed.get("formula")
    if isinstance(formula, str) and formula.strip():
        calculated = calc(formula)
        if calculated is not None and math.isfinite(calculated):
            return calculated
    return to_float(parsed.get("answer"))


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    ``learn`` and ``check`` are lists of answered questions: each item has
    "id", "report", "question" and "answer" (the desk's correct number).

    Useful helpers (provided below):
        score(llm, instructions, items)  -> (accuracy %, rows), one row per
            question: "id", "question", "report", "model_answer",
            "correct_answer", "correct" (1 or 0)
        mistake_text(row)  -> one wrong row as text for the optimizer
        ask(llm, system, user)  -> the model's reply as text

    Suggested steps (Tutorial 11, Part 3):
        1. score INITIAL_INSTRUCTIONS on learn and on check
        2. show some mistakes to llm_creative (your optimizer prompt) and
           ask for better instructions
        3. score the new instructions on check; keep them only if better
        4. repeat up to max_rounds times

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    def classify(question: str) -> str:
        text = question.lower()
        if "by how much" in text:
            return "by_how_much"
        if "average" in text:
            return "average"
        if "ratio" in text:
            return "ratio"
        if "share" in text:
            return "share_change"
        if "growth" in text:
            return "growth"
        if "change" in text:
            return "change"
        return "other"

    def diverse_mistakes(rows: list[dict], limit: int = 12) -> list[dict]:
        groups: dict[str, list[dict]] = {}
        for row in rows:
            if row.get("correct"):
                continue
            groups.setdefault(classify(row["question"]), []).append(row)
        chosen: list[dict] = []
        for kind in ("change", "growth", "share_change", "by_how_much", "average", "ratio", "other"):
            candidates = sorted(groups.get(kind, []), key=lambda row: len(row["report"]))
            if not candidates:
                continue
            chosen.append(candidates[0])
            if len(candidates) > 1 and len(chosen) < limit:
                chosen.append(candidates[-1])
        return chosen[:limit]

    def instruction_text(reply: str) -> str:
        parsed = parse_json(reply)
        value = parsed.get("instructions")
        if isinstance(value, str) and value.strip():
            return value.strip()
        text = reply.strip()
        text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.I)
        return re.sub(r"\s*```$", "", text).strip()

    def make_candidates(
        current: str,
        learn_score: float,
        check_score: float,
        mistakes: list[dict],
        rejected: list[dict],
        count: int,
        round_number: int,
    ) -> list[str]:
        grouped: dict[str, list[dict]] = {}
        for row in mistakes:
            grouped.setdefault(classify(row["question"]), []).append(row)
        examples = []
        for kind, rows in grouped.items():
            examples.append(f"\n## Question family: {kind}")
            examples.extend(mistake_text(row) for row in rows)
        rejected_text = ""
        if rejected:
            rejected_text = "\nPreviously rejected drafts and scores (do not repeat them):\n"
            for item in rejected[-2:]:
                rejected_text += (
                    f"\nScore {item['check_score']:.1f}%:\n"
                    f"{item['instructions'][:2200]}\n"
                )
        system = (
            "You are an optimizer for an LLM equity-research analyst. Infer the "
            "hidden numerical conventions of one desk from the analyst's mistakes. "
            "Different desks use different conventions, so general arithmetic "
            "knowledge is not enough. Diagnose systematic mismatches across the six "
            "question families. Return a complete replacement instruction set, not "
            "a patch. The instructions must work on unseen companies, tables and "
            "questions. Never mention example company names, item IDs, report "
            "values, or rules copied from a single example. Do not add a rounding "
            "rule unless the observed answers justify it."
        )
        strategy_suffixes = (
            "Compare competing hypotheses: absolute difference versus percentage "
            "change; cumulative growth versus compound or average annual growth; "
            "percentage points versus percent change; ratio versus percentage; "
            "positive magnitude versus signed direction. For every 'as a share "
            "of' question, state the numerator, denominator, period order and "
            "whether the answer is a percentage-point difference or another "
            "relative measure. State an exact rule, formula and sign convention "
            "for every question family supported by the evidence.",
            "Keep only general rules that explain several mistakes. Explicitly "
            "cover change, growth, share change, by-how-much, average and ratio "
            "questions plus unresolved ambiguities. Prefer "
            "precise algebraic formulas, row and year selection guidance, and "
            "sign handling over vague prose. Preserve any convention supported by "
            "the current score.",
        )
        candidates: list[str] = []
        for index in range(count):
            user = f"""
Current instructions:
{current}

Current accuracy: learn={learn_score:.1f}%, check={check_score:.1f}%.
Round {round_number}. Selected mistakes, grouped by question family:
{''.join(examples)[:26000]}
{rejected_text}

{strategy_suffixes[index % len(strategy_suffixes)]}

Return JSON only: {{"instructions": "<the complete revised instructions>"}}
""".strip()
            reply = ask(llm_creative, system, user)
            text = instruction_text(reply)
            if text and text not in candidates and text != current:
                candidates.append(text)
        return candidates

    best = INITIAL_INSTRUCTIONS
    best_check, check_rows = score(llm, best, check)
    best_learn, learn_rows = score(llm, best, learn)
    history: list[dict] = [{
        "round": 0,
        "learn_score": round(best_learn, 4),
        "check_score": round(best_check, 4),
        "best_check_score": round(best_check, 4),
        "kept": True,
        "candidate_scores": "[]",
        "instructions": best,
    }]
    rejected: list[dict] = []

    for round_number in range(1, max_rounds + 1):
        remaining = MAX_CALLS - getattr(llm, "calls", lambda: 0)()
        if remaining < 190:
            break
        wanted = 2 if round_number <= 2 and remaining >= 290 else 1
        mistakes = diverse_mistakes(learn_rows)
        candidates = make_candidates(
            best, best_learn, best_check, mistakes, rejected, wanted, round_number
        )
        if not candidates:
            break

        evaluated: list[tuple[float, str]] = []
        for candidate in candidates:
            remaining = MAX_CALLS - getattr(llm, "calls", lambda: 0)()
            if remaining < len(check):
                break
            candidate_score, _ = score(llm, candidate, check)
            evaluated.append((candidate_score, candidate))
        if not evaluated:
            break

        candidate_check, candidate = max(evaluated, key=lambda item: item[0])
        margin = 0.5
        kept = candidate_check > best_check + margin
        history.append({
            "round": round_number,
            "learn_score": round(best_learn, 4),
            "check_score": round(candidate_check, 4),
            "best_check_score": round(max(best_check, candidate_check), 4),
            "kept": kept,
            "candidate_scores": json.dumps(
                [round(value, 4) for value, _ in evaluated]
            ),
            "instructions": candidate,
        })
        if kept:
            best = candidate
            best_check = candidate_check
            best_learn, learn_rows = score(llm, best, learn)
        else:
            rejected.append({"check_score": candidate_check, "instructions": candidate})

        if best_check >= 98.0:
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
