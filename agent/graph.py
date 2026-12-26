"""An isolated LangGraph run for each question, with bounded search and revision."""

from __future__ import annotations

import re
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent.model import (
    TOOLS,
    AgentError,
    Draft,
    Plan,
    Review,
    Verdict,
    decide,
)
from agent.tools import search
from retrieval.scopes import label
from utils.config import AGENT_MAX_SEARCHES, AGENT_TIMEOUT

INSUFFICIENT = (
    "I couldn't verify an answer from the indexed sources. "
    "Please specify the repository, file or error message, or index the relevant material."
)


class State(TypedDict, total=False):
    question: str
    deadline: float
    budget: int
    action: Plan
    attempts: list[Plan]
    candidates: list[dict]
    seen_ids: set[int]
    evidence: list[dict]
    route: str
    draft: Draft
    revisions: int
    trace: list[dict]
    outcome: str
    sources: list[dict]
    answer: str


def _event(state: State, step: str, **details) -> list[dict]:
    return [*state["trace"], {"step": step, **details}]


def _context(docs: list[dict]) -> list[dict]:
    return [
        {"id": i, "source": label(doc), "text": doc["text"][:1000]}
        for i, doc in enumerate(docs, 1)
    ]


def _plan(state: State) -> dict:
    action = decide(
        Plan,
        "Choose a first retrieval tool and one concise search query. Preserve "
        "exact technical symbols, names and error codes. " + TOOLS,
        {"question": state["question"]},
        state["deadline"],
    )
    return {"action": action, "trace": _event(state, "plan", tool=action.tool)}


def _search(state: State) -> dict:
    action = state["action"]
    if len(state["attempts"]) >= state["budget"]:
        raise AgentError("Search limit reached.")
    if monotonic() >= state["deadline"]:
        raise AgentError("Agent time limit reached.", 504)
    hits = search(action.tool, action.query)
    # A search with no new chunks cannot supply a missing fact. Avoid
    # another expensive grading call for the same or smaller evidence set.
    seen_ids = state["seen_ids"]
    found_ids = {doc["chunk_id"] for doc in hits}
    # Keep earlier supporting evidence for multi-part questions.
    unique = {}
    for doc in [*state["evidence"], *hits]:
        key = (doc.get("chunk_id"), label(doc), doc["text"])
        unique.setdefault(key, doc)
    return {
        "attempts": [*state["attempts"], action],
        "seen_ids": seen_ids | found_ids,
        "candidates": list(unique.values())[:10] if found_ids - seen_ids else [],
        "trace": _event(state, "search", tool=action.tool, count=len(hits)),
    }


def _new_action(state: State, review: Review | None) -> Plan | None:
    def signature(plan: Plan) -> tuple:
        return plan.tool, " ".join(plan.query.casefold().split())

    previous = {signature(plan) for plan in state["attempts"]}
    if len(state["attempts"]) >= state["budget"]:
        return None
    choices = []
    if review and review.next_query.strip():
        choices.append(Plan(tool=review.next_tool, query=review.next_query))
    # A scoped tool can return no hits in a documentation-only index.
    choices.append(Plan(tool="search_all", query=state["question"][:500]))
    return next((plan for plan in choices if signature(plan) not in previous), None)


def _grade(state: State) -> dict:
    candidates = state["candidates"]
    selected = state["evidence"] if not candidates else []
    review = None
    if candidates:
        review = decide(
            Review,
            "Select only relevant numeric evidence IDs from the supplied records. "
            "Set sufficient=true only when the selected text directly answers every "
            "part of the original question. If sufficient, use next_tool=search_all "
            "and empty next_query. Otherwise choose a tool and rewrite the search for "
            "the missing information. Preserve identifiers. Avoid previous searches. "
            + TOOLS,
            {
                "question": state["question"],
                "evidence": _context(candidates),
                "searches": [a.model_dump() for a in state["attempts"]],
            },
            state["deadline"],
        )
        ids = list(dict.fromkeys(review.relevant_ids))
        if all(1 <= i <= len(candidates) for i in ids):
            selected = [candidates[i - 1] for i in ids[:5]]
    ready = bool(selected and review and review.sufficient)
    update = {
        "evidence": selected,
        "candidates": [],
        "trace": _event(state, "grade", count=len(selected), sufficient=ready),
    }
    if ready:
        return {**update, "route": "draft"}
    action = _new_action(state, review)
    if not action:
        return {**update, "route": "abstain"}
    return {
        **update,
        "action": action,
        "route": "search",
        "trace": [*update["trace"], {"step": "rewrite", "tool": action.tool}],
    }


def _draft(state: State) -> dict:
    evidence = _context(state["evidence"])
    instruction = (
        "Answer the original question using ONLY these records. Return claims as "
        "a short list. Each item has text (one clear answer point without citation "
        "markers or a sources section) and ids (numeric evidence IDs supporting "
        "that point). Use only IDs present in evidence. Return an empty claims "
        "array if the records are insufficient."
    )
    if state["revisions"]:
        instruction += (
            " The previous answer failed verification. Use only explicit facts."
        )
    draft = decide(
        Draft,
        instruction,
        {"question": state["question"], "evidence": evidence},
        state["deadline"],
    )
    valid = bool(draft.claims) and all(
        all(1 <= i <= len(evidence) for i in claim.ids)
        and not re.search(r"\[\d+\]|\bsources\s*:", claim.text, flags=re.IGNORECASE)
        for claim in draft.claims
    )
    return {
        "draft": draft,
        "trace": _event(state, "draft", count=len(draft.claims)),
        "route": "verify" if valid else "abstain",
    }


def _verify(state: State) -> dict:
    evidence = _context(state["evidence"])
    cited = sorted({i for claim in state["draft"].claims for i in claim.ids})
    verdict = decide(
        Verdict,
        "Check the proposed answer against the cited text. Set supported=true "
        "only when every claim follows from its own cited IDs, with no invented "
        "steps, and the claims collectively answer the original question. "
        "Otherwise set supported=false.",
        {
            "question": state["question"],
            "claims": state["draft"].model_dump()["claims"],
            "evidence": [evidence[i - 1] for i in cited],
        },
        state["deadline"],
    )
    if verdict.supported:
        route = "publish"
    elif state["revisions"] == 0:
        route = "draft"
    else:
        route = "abstain"
    return {
        "route": route,
        "revisions": state["revisions"] + int(not verdict.supported),
        "trace": _event(state, "verify", supported=verdict.supported),
    }


def _publish(state: State) -> dict:
    # Only the application creates source names and citation markers.
    numbers = {}
    sources = []
    lines = []
    for claim in state["draft"].claims:
        markers = []
        for i in dict.fromkeys(claim.ids):
            if i not in numbers:
                doc = state["evidence"][i - 1]
                numbers[i] = len(sources) + 1
                sources.append(
                    {
                        "id": numbers[i],
                        "source": label(doc),
                        "chunk_id": doc["chunk_id"],
                    }
                )
            markers.append(f"[{numbers[i]}]")
        lines.append(claim.text + " " + " ".join(markers))
    answer = lines[0] if len(lines) == 1 else "\n\n".join("- " + line for line in lines)
    return {"answer": answer, "sources": sources, "outcome": "answered"}


def _abstain(state: State) -> dict:
    return {
        "answer": INSUFFICIENT,
        "sources": [],
        "outcome": "insufficient_evidence",
        "trace": _event(state, "abstain"),
    }


def _route(state: State) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(State)
    for name, node in (
        ("plan", _plan),
        ("search", _search),
        ("grade", _grade),
        ("draft", _draft),
        ("verify", _verify),
        ("publish", _publish),
        ("abstain", _abstain),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "grade")
    graph.add_conditional_edges("grade", _route, ["draft", "search", "abstain"])
    graph.add_conditional_edges("draft", _route, ["verify", "abstain"])
    graph.add_conditional_edges("verify", _route, ["publish", "draft", "abstain"])
    graph.add_edge("publish", END)
    graph.add_edge("abstain", END)
    return graph.compile()


GRAPH = build_graph()


def run_agent(question: str, *, max_searches: int = AGENT_MAX_SEARCHES) -> dict:
    """Run one isolated investigation. Only return public output and event metadata."""
    question = question.strip()
    if not question or len(question) > 4000:
        raise ValueError("Question must have 1 to 4000 characters")
    if not 1 <= max_searches <= 5:
        raise ValueError("max_searches must be between 1 and 5")
    state = GRAPH.invoke(
        {
            "question": question,
            "deadline": monotonic() + AGENT_TIMEOUT,
            "budget": max_searches,
            "evidence": [],
            "attempts": [],
            "trace": [],
            "seen_ids": set(),
            "revisions": 0,
        },
        config={"recursion_limit": 2 * max_searches + 10},
    )
    return {key: state[key] for key in ("answer", "sources", "outcome", "trace")}
