# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Reproducing the run

```powershell
python hw5.py --desk public_desk
```

The final public-desk run took 4.4 minutes and used 744 of the 1,500 allowed
model calls. It wrote `best_instructions.txt`, `history.csv` and `results.csv`.

### How the learning loop works

![Self-improving analyst loop](docs/learning_loop.svg)

The initial instructions describe ordinary table reading and calculation but
contain no Harbour Equity Research convention. Each candidate instruction set
is scored on the answered questions with temperature-zero `llm`. The analyst in
`answer()` asks for both an arithmetic formula and a numerical answer. The
provided `calc()` helper evaluates a valid formula before falling back to the
reported number, which removes avoidable arithmetic slips without changing the
reasoning task.

`improve()` classifies wrong answers by wording into change, growth, share
change, by-how-much, average and ratio families. It shows the optimizer diverse
mistakes from every available family instead of many errors of one kind. The
`llm_creative` prompt asks the optimizer to compare competing conventions such
as amount versus percentage, percentage points versus percent change, total
change versus CAGR, and ratio versus percentage. It must return a complete,
general instruction set and is forbidden from copying company names, values or
question IDs.

Rounds 1 and 2 generate two independent candidates at temperature 0.8; later
rounds use one. Every candidate is scored on `check.json`, and the strongest
candidate is kept only when it exceeds the current best by more than 0.5
percentage points. This margin is half a question on the 100-item check set.
Rejected drafts and their scores are included in later optimizer prompts so the
loop does not repeatedly propose the same rules. It stops at five rounds, when
fewer than 190 calls remain, or when the best check score reaches 98%.

### Scores and learning curve

![Check score by round and final test score](docs/score_curve.svg)

| Round | Current learn score | Candidate check score | Best check score | Kept |
|---:|---:|---:|---:|---|
| 0 | 57.5% | 56.0% | 56.0% | Initial instructions |
| 1 | 57.5% | 86.0% | 86.0% | Yes |
| 2 | 85.0% | 100.0% | 100.0% | Yes |

Round 1 evaluated two candidates at 86% and 80%. Round 2 evaluated two
candidates at 76% and 100%. The final test score was **100/100 (100%)**, with no
incorrect rows in `results.csv`. The run used 744 model calls and
1,167,287 input / 353,572 output tokens. It remained well below both the
1,500-call and 30-minute limits.

### What the loop learned about the house style

The final instructions in `best_instructions.txt` infer several conventions
that were absent from the starting prompt:

1. `By how much` questions report the movement in the item's native units, not
   a percentage, with an explicit increase or decrease oriented to a positive
   magnitude in the named direction.
2. An ordinary `change` is a signed total percentage change across the stated
   span, including when the span is several years.
3. `Growth` over multiple years uses compound annual growth,
   `100 * ((new / old) ** (1 / n) - 1)`, rather than cumulative change.
4. An `as a share of` question first computes `100 * numerator / denominator`;
   a change in that share is a signed percentage-point difference between the
   two share levels.
5. A ratio remains a decimal quotient, whereas a percentage or share is
   multiplied by 100. Changes in reported rates use percentage points.
6. Direction runs from the earlier period to the later period, and intermediate
   calculations keep full precision.

The instructions are broadly correct, but two parts remain slightly fragile.
Rule 6 does not explicitly write the arithmetic-mean formula for a question
that asks for the average of one line item across named years; it only says not
to average unless the question requests it. Rule 10 says to report an undefined
relative change instead of substituting another operation. The required output
is a number, so that is an appropriate warning but not an executable fallback
for a future private question with a zero or non-positive base. Neither edge
case occurred in the 100 test questions.

The final analyst makes **no mistake on `test.json`**, so there is no remaining
test error to invent. The closest failure mode appeared in an exploratory
candidate with a 92% check score and a 93% test score: seven `By how much`
questions were answered with the wrong sign or with a relative rate. For
example, `T003` asked how much interest income decreased and the candidate
returned `-89` instead of `89`; `T017` and `T044` returned a relative rate
instead of a native-unit increment. That draft treated the generic word
"change" as overriding "by how much". The loop rejected it because its check
score did not beat the 100% best version. The final instructions explicitly
rank the requested operation before applying a sign or percentage convention.

### Validation

- `answer()` makes one model call per question and recalculates valid formulas.
- The final test run completed in 4.4 minutes, with 744 improve-phase calls.
- `history.csv` contains the initial baseline and both accepted rounds.
- `results.csv` contains 100 test rows and 100 correct answers.
- The final instructions are generated from `learn.json` and selected only on
  `check.json`; no public desk rule is hardcoded in `hw5.py`.

## Reflection

The English reflection is available in [reflection.md](reflection.md).
