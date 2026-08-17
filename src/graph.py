"""The LangGraph agent: planner -> generate -> execute -> check (retry loop) -> respond."""
import re
import sqlite3
import textwrap
from datetime import datetime
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.graph import StateGraph, START, END

from src.config import DB_PATH, OUTPUT_DIR, MAX_RETRIES
from src.llm import call_llm
from src.sandbox import run_in_sandbox
from src.prompts import (PLANNER_SYSTEM, CODER_SYSTEM_BASE, CODER_CHART_RULES,
                         RESPONDER_SYSTEM, parse_plan, strip_code_fences)

_VERBOSE = True


class AgentState(TypedDict):
    question: str
    schema: str
    plan: str
    needs_chart: bool
    chart_path: str
    code: str
    output: str
    error: str
    retries: int
    attempts: list
    answer: str


def get_schema_summary() -> str:
    """Compact 'Table x: col (TYPE), ...' schema string (small prompts)."""
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        lines = []
        for t in pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;", conn
        )["name"]:
            cols = pd.read_sql(f'PRAGMA table_info("{t}");', conn)
            lines.append(
                f"Table {t}: "
                + ", ".join(f"{r['name']} ({r['type']})" for _, r in cols.iterrows())
            )
    return "\n".join(lines)


def _slugify(text: str, max_len: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len]


def plan_node(state: AgentState) -> dict:
    schema = state["schema"] or get_schema_summary()
    raw = call_llm(PLANNER_SYSTEM,
                   f"Database schema:\n{schema}\n\nQuestion: {state['question']}")
    plan_text, needs_chart = parse_plan(raw)
    chart_path = ""
    if needs_chart:
        fname = f"{datetime.now():%Y%m%d_%H%M%S}_{_slugify(state['question'])}.png"
        chart_path = str(OUTPUT_DIR / fname)
    if _VERBOSE:
        print(f"PLAN (chart: {'yes' if needs_chart else 'no'}):")
        print(textwrap.indent(plan_text, "   "))
    return {"schema": schema, "plan": plan_text,
            "needs_chart": needs_chart, "chart_path": chart_path}


def generate_node(state: AgentState) -> dict:
    system = CODER_SYSTEM_BASE + (CODER_CHART_RULES if state["needs_chart"] else "")
    user = (f"Database schema:\n{state['schema']}\n\n"
            f"Question: {state['question']}\n\nPlan:\n{state['plan']}")
    if state["error"]:
        user += (f"\n\nYour previous code FAILED.\nPrevious code:\n{state['code']}\n\n"
                 f"Error / traceback:\n{state['error']}\n\n"
                 "Fix the problem and reply with the corrected full program.")
    code_text = strip_code_fences(call_llm(system, user))
    if _VERBOSE:
        tag = f"(retry {state['retries']})" if state["error"] else "(first attempt)"
        print(f"GENERATE {tag}:\n{textwrap.indent(code_text, '   ')}")
    return {"code": code_text}


def execute_node(state: AgentState) -> dict:
    r = run_in_sandbox(state["code"], chart_path=state["chart_path"])
    attempt = {"code": state["code"], "ok": r["ok"],
               "error": r["stderr"], "elapsed": r["elapsed"]}
    if _VERBOSE:
        icon = "OK" if r["ok"] else "FAILED"
        detail = r["stdout"] if r["ok"] else (r["stderr"].splitlines()[-1] if r["stderr"] else "?")
        print(f"EXECUTE {icon} ({r['elapsed']}s): {detail[:120]}")
    return {"output": r["stdout"],
            "error": "" if r["ok"] else (r["stderr"] or "Unknown execution failure."),
            "attempts": state["attempts"] + [attempt]}


def check_node(state: AgentState) -> dict:
    if not state["error"] and not state["output"]:
        return {"error": "Code ran but printed nothing. You MUST print() the final answer."}
    if not state["error"] and state["needs_chart"] and not Path(state["chart_path"]).exists():
        return {"error": ("Code ran but no chart file was created. You MUST save the figure "
                          "with plt.savefig(CHART_PATH, dpi=120, bbox_inches='tight').")}
    return {}


def route_after_check(state: AgentState) -> str:
    return "retry" if (state["error"] and state["retries"] < MAX_RETRIES) else "respond"


def bump_retries(state: AgentState) -> dict:
    return {"retries": state["retries"] + 1}


def respond_node(state: AgentState) -> dict:
    if state["error"]:
        answer = (f"Analysis failed after {state['retries']} retries. "
                  f"Last error: {state['error'].splitlines()[-1]}")
    else:
        chart_note = (f"\n(A chart was saved to {Path(state['chart_path']).name}.)"
                      if state["needs_chart"] else "")
        answer = call_llm(RESPONDER_SYSTEM,
                          f"Question: {state['question']}\n\n"
                          f"Program output:\n{state['output']}{chart_note}")
    if _VERBOSE:
        print(f"ANSWER: {answer.strip()}")
    return {"answer": answer}


def build_agent(verbose: bool = True):
    """Compile and return the agent graph."""
    global _VERBOSE
    _VERBOSE = verbose
    builder = StateGraph(AgentState)
    builder.add_node("planner", plan_node)
    builder.add_node("generate", generate_node)
    builder.add_node("execute", execute_node)
    builder.add_node("check", check_node)
    builder.add_node("bump_retries", bump_retries)
    builder.add_node("respond", respond_node)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "generate")
    builder.add_edge("generate", "execute")
    builder.add_edge("execute", "check")
    builder.add_conditional_edges("check", route_after_check,
                                  {"retry": "bump_retries", "respond": "respond"})
    builder.add_edge("bump_retries", "generate")
    builder.add_edge("respond", END)
    return builder.compile()


def run_question(agent, question: str) -> AgentState:
    """Fresh state in, final state out."""
    return agent.invoke({
        "question": question, "schema": "", "plan": "", "needs_chart": False,
        "chart_path": "", "code": "", "output": "", "error": "",
        "retries": 0, "attempts": [], "answer": "",
    })
