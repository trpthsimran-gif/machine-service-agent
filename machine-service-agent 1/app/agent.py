"""The agent. LangGraph connects small steps and decides which one runs next.

predict -> OK: stop
        -> WATCH: stop, a person should look
        -> ALARM: search manual -> write ticket -> check ticket -> done
                                      ^______ refused once ____|
                                   refused twice: use the safe template
                   no page fits: say so, and ask a specialist
The same agent works for every machine type. It never repairs or orders anything. It only drafts a ticket for a person.
"""
import re
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from app import manual, model
from app.machines import MachineType
from app.writer import Draft, TemplateWriter


class State(TypedDict, total=False):
    machine: MachineType
    readings: np.ndarray
    own_manual: list[dict] | None  # pages of an uploaded PDF, if there is one
    prediction: dict
    facts: list[str]
    pages: list[dict]
    draft: Draft
    written_by: str
    problem: str
    refused: int
    tokens_in: int
    tokens_out: int


def fault_name(state: State) -> str:
    return state["machine"].faults[state["prediction"]["fault"]]


def _numbers(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def find_problem(draft: Draft, pages: list[dict], facts: list[str]) -> str:
    """Guardrail: the ticket may use only what the manual pages and sensor facts really say."""
    known = {p["id"] for p in pages}
    if not draft.manual_ids or not set(draft.manual_ids) <= known:
        return "It must name at least one given manual page, and no other pages."
    if not draft.steps:
        return "It has no repair steps."
    source = " ".join(p["text"] + " " + p["title"] for p in pages if p["id"] in draft.manual_ids)
    parts = set(re.findall(r"\b[A-Z]{2}-\d+\b", " ".join(draft.steps) + draft.cause))
    if wrong := parts - set(re.findall(r"\b[A-Z]{2}-\d+\b", source)):
        return f"Part {', '.join(sorted(wrong))} is not in the manual pages it names."
    steps = " ".join(re.sub(r"^\s*(?:step\s*)?\d+[.):]\s*", "", s, flags=re.I) for s in draft.steps)
    if wrong := _numbers(steps) - _numbers(source) - _numbers(" ".join(facts)):
        return f"The number {min(wrong):g} is not in the manual pages it names."
    return ""


def build(writer):
    def predict(state: State):
        return {"prediction": model.check(state["machine"], state["readings"]), "refused": 0, "problem": "",
                "tokens_in": 0, "tokens_out": 0}

    def search(state: State):
        rows = model.changes(state["machine"], state["readings"])
        facts = [f"{r['name']} is {r['direction']}: normally {r['normal']}, now {r['now']} {r['unit']}"
                 for r in rows] or ["No single sensor has moved far from its normal value"]
        words = " ".join(f"{r['name']} {'rises high' if r['direction'] == 'up' else 'falls low'}" for r in rows)
        return {"facts": facts, "pages": manual.search(state["machine"], f"{fault_name(state)} {words}",
                                                        state.get("own_manual"))}

    def write(state: State):
        draft, used_in, used_out = writer.write(state["machine"].name, fault_name(state), state["facts"],
                                                state["pages"], state["problem"])
        return {"draft": draft, "written_by": writer.name,
                "tokens_in": state["tokens_in"] + used_in, "tokens_out": state["tokens_out"] + used_out}

    def no_page(state: State):
        return {"written_by": "no AI, because no manual page fits", "draft": Draft(
            cause=f"{fault_name(state)}. No fitting page was found in the manual.",
            steps=["A specialist must decide the repair."], manual_ids=[])}

    def check(state: State):
        problem = find_problem(state["draft"], state["pages"], state["facts"])
        return {"problem": problem, "refused": state["refused"] + bool(problem)}

    def safe_template(state: State):
        backup = TemplateWriter()
        draft, _, _ = backup.write(state["machine"].name, fault_name(state), state["facts"], state["pages"])
        return {"draft": draft, "written_by": f"{backup.name}, because the AI draft was refused"}

    graph = StateGraph(State)
    for name, step in [("predict", predict), ("search", search), ("no_page", no_page), ("write", write), ("check", check),
                       ("safe_template", safe_template)]:
        graph.add_node(name, step)
    graph.add_edge(START, "predict")
    graph.add_conditional_edges("predict", lambda s: "search" if s["prediction"]["status"] == "ALARM" else END,
                                ["search", END])
    graph.add_conditional_edges("search", lambda s: "write" if s["pages"] else "no_page", ["write", "no_page"])
    graph.add_edge("no_page", END)
    graph.add_edge("write", "check")
    graph.add_conditional_edges("check", lambda s: END if not s["problem"] else
                                "write" if s["refused"] < 2 else "safe_template", ["write", "safe_template", END])
    graph.add_edge("safe_template", END)
    return graph.compile()
