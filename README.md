# Autonomous Data-Analyst Agent

An autonomous data-analyst agent built with **LangGraph**: it plans an analysis, writes pandas/SQL code, executes it in a **sandboxed subprocess**, **self-corrects from tracebacks**, and generates charts — demonstrated end-to-end on the Olist e-commerce database (~100k orders, 11 relational tables).

**Headline result: 19/20 (95%) final-answer accuracy** on a hand-built 20-question benchmark with live-computed gold answers — 95% on the first attempt, evaluated with a unit-tested scorer.

Runs entirely on **free-tier infrastructure**: Groq (Llama 3.3 70B) as the primary LLM, Gemini as an automatic fallback, no GPU required. Companion project to my fine-tuned Text-to-SQL model ([text2sql-qlora](https://github.com/Cosmox999/text2sql-qlora)), which this agent can call as an **MCP tool** for SQL generation.

---

## How it works

```
                     +---------------- traceback fed back ----------------+
                     v                                                    |
question --> [planner] --> [generate code] --> [execute in sandbox] --> [check] --+  error & retries left
                 |                                                        |
                 +-- decides: chart or text?                              +--> [respond] --> answer (+ PNG)
                                                                     success OR retries exhausted
```

1. **Planner** — writes a short analysis plan (tables, joins, aggregations) and routes the question: chart or text answer.
2. **Generate** — writes Python (pandas + SQL) implementing the plan. On a retry, it also sees the exact traceback of its failed attempt.
3. **Execute** — runs the code in an isolated subprocess (defenses below).
4. **Check** — conditional edge: on failure, loop back with the error (max 3 retries); a "successful" run that printed nothing, or skipped a required chart, also counts as failure.
5. **Respond** — turns raw program output into a concise final answer.

## Sandbox: every defense attack-tested

LLM-generated code is untrusted by definition. Each attempt runs in a separate subprocess with four defenses — and the test suite in Notebook 2 attacks each one before the agent is allowed to use it:

| Defense | Implementation | Protects against |
|---|---|---|
| Hard timeout | `subprocess.run(..., timeout=...)`, then killed | infinite loops, runaway queries |
| Stripped environment | child process receives no API keys | secret exfiltration by generated code |
| Read-only database | SQLite URI `mode=ro` | `DROP` / `DELETE` / any write |
| Isolated working dir | fresh temp directory per run | clobbering project files |

The harness (not the LLM) also controls where chart files are written: the model decides *what* to draw, never *where* to write.

## Evaluation: execution-accuracy philosophy

The self-correction loop fixes *mechanical* errors (code that crashes). It cannot see *conceptual* errors (code that runs cleanly and computes the wrong thing). The benchmark is designed to measure both:

- **20 hand-written questions** over Olist (`eval/questions.json`), tagged by skill: simple aggregates, group/rank, multi-table joins, temporal reasoning on TEXT timestamps.
- **Gold answers are never hardcoded** — each question carries hand-written gold SQL, executed against the read-only database at eval time.
- **Unit-tested scorer**: numeric match with 0.5% relative tolerance + rounding acceptance; normalized substring match for strings; scored over program output and final answer combined.

| Metric | Result |
|---|---|
| Final-answer accuracy | **19/20 (95%)** |
| Correct on first attempt | 95% |
| Failure mode of the single miss | mechanical (join attempted in pandas, repeated sandbox timeouts) |

![Accuracy summary](eval/results/accuracy_summary.png)

![Attempts per question](eval/results/attempts_per_question.png)

Full per-question results: [`eval/results/eval_results.csv`](eval/results/eval_results.csv). The failure analysis (Notebook 4) classifies every miss as mechanical vs conceptual — the same methodology as the error analysis in my Text-to-SQL project.

## Stretch goal: the fine-tuned specialist as an MCP tool

Notebook 5 connects the two portfolio projects. My QLoRA fine-tune of Qwen2.5-Coder-3B (72.3% execution accuracy on Spider) is wrapped as a real **Model Context Protocol server** (`src/mcp_server.py`) exposing a `generate_sql` tool, verified with a live client round-trip. A **hybrid agent variant** then uses the specialist's SQL on the first attempt and falls back to the generalist coder on retries — compared head-to-head against the generalist on the 5 hardest benchmark questions.

## Repository structure

```
├── notebooks/            # the build, one step per notebook
│   ├── 01_setup_and_skeleton.ipynb     # env, keys, read-only DB, one-node graph
│   ├── 02_agent_loop.ipynb             # full graph + sandbox (attack-tested) + retry loop
│   ├── 03_charting_and_polish.ipynb    # chart routing, headless matplotlib sandbox
│   ├── 04_evaluation.ipynb             # code -> src/, 20-question benchmark, results
│   └── 05_mcp_text2sql_tool.ipynb      # fine-tuned model as MCP tool, specialist vs generalist
├── src/                  # importable agent core (written by Notebook 4)
│   ├── config.py         # paths, models, limits
│   ├── llm.py            # Groq primary + Gemini fallback + exponential backoff
│   ├── sandbox.py        # subprocess isolation, timeout, stripped env, read-only DB
│   ├── prompts.py        # all prompts in one reviewable place
│   ├── graph.py          # the LangGraph agent
│   └── mcp_server.py     # MCP server exposing the fine-tuned Text-to-SQL model
├── eval/
│   ├── questions.json    # 20 questions + hand-written gold SQL
│   └── results/          # accuracy charts + per-question CSV
├── requirements.txt
└── .env.example          # key names (real keys live in gitignored .env)
```

## Quick start

```bash
git clone https://github.com/Cosmox999/autonomous-data-analyst-agent.git
cd autonomous-data-analyst-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Keys (both free, no card): console.groq.com and aistudio.google.com
cp .env.example .env       # then paste your real keys into .env

# 2. Database (free Kaggle download, ~49 MB zip)
#    https://www.kaggle.com/datasets/terencicp/e-commerce-dataset-by-olist-as-an-sqlite-database
#    Place olist.sqlite (or the zip) in data/ — Notebook 1 auto-extracts the zip.

# 3. Run the notebooks in order (01 -> 05), or use the agent directly:
python -c "
import sys; sys.path.insert(0, '.')
from src.graph import build_agent, run_question
agent = build_agent(verbose=True)
print(run_question(agent, 'Which state has the most customers?')['answer'])
"
```

Reproduce the full evaluation by running `notebooks/04_evaluation.ipynb` (~15 minutes on free-tier rate limits).

## Tech stack

LangGraph · Groq (Llama 3.3 70B) · Gemini (fallback) · Model Context Protocol (MCP) · pandas · SQLite · matplotlib · Transformers + PEFT (Notebook 5, fine-tuned specialist)

## Limitations and future work

- The sandbox is process-level isolation, not a VM — Docker/gVisor is the production upgrade.
- The specialist model runs on CPU by default (30–90 s/query); 4-bit GPU loading (as in the companion project) or a quantized GGUF build cuts this dramatically.
- The benchmark is 20 questions: large enough to expose failure modes, small enough to hand-verify every gold answer.
- Planned: a Streamlit dashboard over `src/` (ask tab with live agent trace + eval results tab).

## Credits and license

- Code: MIT License.
- Data: [Olist e-commerce dataset (SQLite build by terencicp)](https://www.kaggle.com/datasets/terencicp/e-commerce-dataset-by-olist-as-an-sqlite-database), CC BY-NC 4.0 — not redistributed in this repository.
- Companion project: [text2sql-qlora](https://github.com/Cosmox999/text2sql-qlora) — QLoRA fine-tune of Qwen2.5-Coder-3B on Spider (72.3% execution accuracy; 74.0% with execution-guided retry).
