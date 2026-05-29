# AutoGen Research Pipeline

A multi-agent research system built with [AutoGen](https://github.com/microsoft/autogen).
Five specialised agents collaborate, coordinated by a custom speaker-selection
state machine, to turn a single research question into a cited markdown report.

## Architecture

```
                      ┌──────────────┐
                      │   Executor   │ ◀── runs every tool call
                      │ (UserProxy)  │
                      └──────┬───────┘
                             │
   ┌─────────┐   plan    ┌───┴────┐  research   ┌────────────┐
   │ Planner │──────────▶│ Critic │────────────▶│ Researcher │
   └─────────┘           └────────┘             └─────┬──────┘
        ▲                    │                        │  web_search
        └─ revise ───────────┘                        │  fetch_url
                                                      │  remember
                                                      ▼
                       ┌──────────┐  draft   ┌────────────────┐
                       │  Writer  │◀────────│   (notes DB)   │
                       └────┬─────┘          └────────────────┘
                            │  recall, save_report
                            ▼
                       ┌──────────┐   verify   ┌─────────────┐
                       │  Critic  │──────────▶ │ FactChecker │
                       └──────────┘            └─────────────┘
```

### Agents

| Agent         | Responsibility                                                    |
|---------------|-------------------------------------------------------------------|
| `Planner`     | Decomposes the question into 3–6 sub-questions                    |
| `Critic`      | Audits both the plan and the final draft                          |
| `Researcher`  | Searches the web, fetches pages, stores atomic facts as notes     |
| `Writer`      | Reads notes via `recall`, drafts markdown report, saves to disk   |
| `FactChecker` | Re-fetches sources to verify the draft's claims                   |
| `Executor`    | A `UserProxyAgent` — only it actually executes registered tools   |

### Tools (in `tools/research_tools.py`)

- `web_search(query, max_results)` — DuckDuckGo HTML scrape, no key needed
- `fetch_url(url, max_chars)` — clean visible-text extraction with BeautifulSoup
- `remember(topic, content, source)` — persists a note into a SQLite DB
- `recall(topic, limit)` — retrieves notes by topic substring
- `save_report(title, markdown_body)` — writes the final `.md` file

Each tool is registered on the LLM side of researcher/writer/fact-checker and
on the execution side of the `Executor`, so the LLM gets a proper function
schema and the actual Python call happens in one place.

### Speaker selection

A custom `speaker_selection_method` in `main.py` implements a small state
machine: `plan → critique_plan → research → write → critique_draft →
fact_check → finalize`. Any message that contains an unresolved tool call is
automatically routed to the Executor. This is more predictable than letting
the GroupChatManager pick speakers via LLM each turn.

### Persistent memory

Notes live in `output/memory.sqlite`, so later runs can build on earlier
research — try running the pipeline twice on related questions and watch
`recall` surface earlier findings.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."          # default provider
# or:  export PROVIDER=anthropic ANTHROPIC_API_KEY=...
# or:  export PROVIDER=ollama  (needs a local Ollama running)

python main.py "How is small modular nuclear reactor tech evolving?"
```

The final report appears in `output/<title>_<timestamp>.md`.

## Extending

- **Add an agent**: drop a new `AssistantAgent` into `agents/team.py`, then
  insert a phase into the state machine in `main.py`.
- **Add a tool**: add a typed function in `tools/research_tools.py` and
  append it to `tool_specs` in `team.py`.
- **Vector memory**: replace the SQLite notes with Chroma or LanceDB by
  swapping the `remember`/`recall` implementations — the agent contract
  stays the same.
- **Human-in-the-loop**: set `human_input_mode="ALWAYS"` on the Executor
  to approve each tool call interactively.
