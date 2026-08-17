"""All agent prompts + parsing helpers."""
import re

PLANNER_SYSTEM = (
    "You are a senior data analyst. Given a database schema and a question, write a SHORT "
    "numbered plan (2-4 steps): which tables to use, which joins, which aggregations. "
    "Plain text only, no code.\n"
    "Then, on the very last line, write exactly 'CHART: yes' if the question asks to plot, "
    "visualize, graph, or show a trend/distribution/comparison as a figure, "
    "or 'CHART: no' if a text/number answer is enough."
)

CODER_SYSTEM_BASE = (
    "You are a data analyst writing Python for a sandbox.\n"
    "Already available (do NOT create or import them): `conn` - an OPEN READ-ONLY sqlite3 "
    "connection, `pd` - pandas, and `plt` - matplotlib.pyplot (headless Agg backend).\n"
    "Rules:\n"
    "1. Query the database ONLY via pd.read_sql(..., conn).\n"
    "2. The database is read-only: SELECT queries only.\n"
    "3. print() the final answer with a short label.\n"
    "4. Reply with ONLY Python code - no explanations, no markdown fences.\n"
)

CODER_CHART_RULES = (
    "5. This question REQUIRES a chart. Build ONE clear matplotlib figure (title + axis "
    "labels) and save it with plt.savefig(CHART_PATH, dpi=120, bbox_inches='tight'). "
    "CHART_PATH is already defined - use it as-is. Do NOT call plt.show(). "
    "Also print() the key numbers behind the chart."
)

RESPONDER_SYSTEM = (
    "You are a data analyst reporting results. Given a question and the raw program output, "
    "answer the question in 1-2 clear sentences using the exact numbers from the output. "
    "If a chart was saved, mention it. If the output indicates failure, say so briefly."
)


def parse_plan(raw: str) -> tuple:
    """Split the planner's reply into (plan_text, needs_chart)."""
    match = re.search(r"CHART:\s*(yes|no)", raw, flags=re.IGNORECASE)
    needs_chart = bool(match and match.group(1).lower() == "yes")
    plan_text = re.sub(r"CHART:\s*(yes|no)\s*$", "", raw, flags=re.IGNORECASE).strip()
    return plan_text, needs_chart


def strip_code_fences(text: str) -> str:
    """Remove ```python fences the LLM often adds despite instructions."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()
