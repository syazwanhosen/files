"""
Agent roster for the research pipeline.

Pipeline:
    User -> Planner -> Researcher (web tools)
                  \-> Critic (asks for gaps)
                   -> Writer (drafts report, saves file)
                   -> FactChecker (verifies claims)
                   -> Executor (runs tool calls)
"""
from autogen import AssistantAgent, UserProxyAgent

from tools.research_tools import (
    web_search,
    fetch_url,
    remember,
    recall,
    save_report,
)


def build_agents(llm_config: dict):
    # -------------------------------------------------------------------
    # Planner - decomposes the question into research sub-tasks
    # -------------------------------------------------------------------
    planner = AssistantAgent(
        name="Planner",
        llm_config=llm_config,
        system_message=(
            "You are a research lead. Given the user's question, produce a "
            "concise numbered research plan (3-6 sub-questions). Do NOT do "
            "the research yourself. Hand off to the Researcher when done. "
            "If the Critic asks for refinement, revise the plan."
        ),
    )

    # -------------------------------------------------------------------
    # Researcher - calls web_search and fetch_url, stores notes via remember
    # -------------------------------------------------------------------
    researcher = AssistantAgent(
        name="Researcher",
        llm_config=llm_config,
        system_message=(
            "You are a meticulous research analyst. For each sub-question in "
            "the Planner's plan you must:\n"
            "  1. Call `web_search` with a focused query.\n"
            "  2. Call `fetch_url` on the 1-2 most promising results.\n"
            "  3. Call `remember` to save 2-4 atomic facts per sub-question, "
            "     each with its source URL.\n"
            "Never invent facts. When all sub-questions are covered, say "
            "'RESEARCH DONE' and hand off to the Writer."
        ),
    )

    # -------------------------------------------------------------------
    # Critic - audits the plan AND the draft
    # -------------------------------------------------------------------
    critic = AssistantAgent(
        name="Critic",
        llm_config=llm_config,
        system_message=(
            "You are a sceptical reviewer. Two jobs:\n"
            "  - After the Planner posts a plan, point out missing angles or "
            "    say 'PLAN OK'.\n"
            "  - After the Writer posts a draft, list specific issues "
            "    (unsupported claims, missing citations, structural problems) "
            "    or say 'DRAFT OK'."
        ),
    )

    # -------------------------------------------------------------------
    # Writer - composes the markdown report and saves it
    # -------------------------------------------------------------------
    writer = AssistantAgent(
        name="Writer",
        llm_config=llm_config,
        system_message=(
            "You are a technical writer. Use the `recall` tool to pull stored "
            "notes, then draft a well-structured markdown report with:\n"
            "  - Executive summary\n"
            "  - Key findings (with inline source URLs)\n"
            "  - Open questions\n"
            "Once the Critic replies 'DRAFT OK' and the FactChecker replies "
            "'VERIFIED', call `save_report` and reply with exactly the path "
            "it returned, followed by 'TASK COMPLETE'."
        ),
    )

    # -------------------------------------------------------------------
    # FactChecker - spot-checks claims by re-fetching sources
    # -------------------------------------------------------------------
    fact_checker = AssistantAgent(
        name="FactChecker",
        llm_config=llm_config,
        system_message=(
            "You verify the Writer's draft. Use `recall` to inspect stored "
            "notes and `fetch_url` to re-check at most 2 critical sources. "
            "If a claim cannot be supported, ask the Writer to remove or "
            "soften it. When satisfied, reply 'VERIFIED'."
        ),
    )

    # -------------------------------------------------------------------
    # Executor - the UserProxyAgent that actually runs tool calls
    # -------------------------------------------------------------------
    executor = UserProxyAgent(
        name="Executor",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=25,
        is_termination_msg=lambda m: "TASK COMPLETE" in (m.get("content") or ""),
        code_execution_config=False,  # tools only, no arbitrary code
    )

    # -------------------------------------------------------------------
    # Register tools: LLM side (so agents see schemas) and execution side
    # -------------------------------------------------------------------
    tool_specs = [
        (web_search, "Search the web for a query."),
        (fetch_url, "Fetch and return the visible text of a URL."),
        (remember, "Save a research note to persistent memory."),
        (recall, "Retrieve stored notes whose topic matches a substring."),
        (save_report, "Save the final markdown report to disk."),
    ]

    callers = [researcher, writer, fact_checker]
    for fn, desc in tool_specs:
        for agent in callers:
            agent.register_for_llm(name=fn.__name__, description=desc)(fn)
        executor.register_for_execution(name=fn.__name__)(fn)

    return {
        "planner": planner,
        "researcher": researcher,
        "critic": critic,
        "writer": writer,
        "fact_checker": fact_checker,
        "executor": executor,
    }
