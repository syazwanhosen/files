"""
Multi-agent research pipeline orchestrated by a GroupChat with a
custom speaker-selection function for predictable hand-offs.

Usage:
    export OPENAI_API_KEY=...
    python main.py "How is small modular nuclear reactor tech evolving in 2026?"
"""
from __future__ import annotations

import sys
from typing import List

from autogen import GroupChat, GroupChatManager

from agents.team import build_agents
from config.llm_config import get_llm_config


def make_speaker_selector(agents: dict):
    """
    Deterministic-ish state machine controlling who speaks next.

    Phases:
        plan -> critique_plan -> research -> write -> critique_draft
             -> fact_check -> write (finalize) -> done
    """
    state = {"phase": "plan"}

    planner = agents["planner"]
    researcher = agents["researcher"]
    critic = agents["critic"]
    writer = agents["writer"]
    fact_checker = agents["fact_checker"]
    executor = agents["executor"]

    def select(last_speaker, groupchat) -> "object":
        last_msg = groupchat.messages[-1] if groupchat.messages else {}
        content = (last_msg.get("content") or "").upper()

        # Tool calls always go through the Executor next
        if last_msg.get("tool_calls"):
            return executor

        phase = state["phase"]

        if phase == "plan":
            state["phase"] = "critique_plan"
            return critic

        if phase == "critique_plan":
            if "PLAN OK" in content:
                state["phase"] = "research"
                return researcher
            # critic asked for revisions
            state["phase"] = "plan"
            return planner

        if phase == "research":
            if "RESEARCH DONE" in content:
                state["phase"] = "write"
                return writer
            return researcher  # keep researching

        if phase == "write":
            state["phase"] = "critique_draft"
            return critic

        if phase == "critique_draft":
            if "DRAFT OK" in content:
                state["phase"] = "fact_check"
                return fact_checker
            state["phase"] = "write"
            return writer

        if phase == "fact_check":
            if "VERIFIED" in content:
                state["phase"] = "finalize"
                return writer
            state["phase"] = "write"
            return writer

        if phase == "finalize":
            return None  # let manager auto-pick / terminate

        return None

    return select


def run(question: str) -> None:
    llm_config = get_llm_config()
    agents = build_agents(llm_config)

    group = GroupChat(
        agents=list(agents.values()),
        messages=[],
        max_round=40,
        speaker_selection_method=make_speaker_selector(agents),
    )
    manager = GroupChatManager(groupchat=group, llm_config=llm_config)

    agents["executor"].initiate_chat(
        manager,
        message=(
            "Research question for the team:\n\n"
            f"{question}\n\n"
            "Planner: produce a plan first."
        ),
    )


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or (
        "What are the leading approaches to retrieval-augmented generation "
        "in 2026, and what are their main trade-offs?"
    )
    run(q)
