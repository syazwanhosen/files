"""
Custom tools the agents can call.
Each tool is a plain Python function with type hints + docstring -
AutoGen turns it into an OpenAI function-call schema automatically.
"""
from __future__ import annotations

import json
import os
import sqlite3
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, List, Dict
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
MEMORY_DB = OUTPUT_DIR / "memory.sqlite"


# ---------------------------------------------------------------------------
# Web search via DuckDuckGo HTML endpoint (no API key needed)
# ---------------------------------------------------------------------------
def web_search(
    query: Annotated[str, "Search query"],
    max_results: Annotated[int, "Max number of results, 1-10"] = 5,
) -> str:
    """Search the public web and return a JSON list of {title, url, snippet}."""
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    headers = {"User-Agent": "Mozilla/5.0 (AutoGen Research Bot)"}
    try:
        r = httpx.get(url, headers=headers, timeout=20.0, follow_redirects=True)
        r.raise_for_status()
    except Exception as e:
        return json.dumps({"error": f"search failed: {e}"})

    soup = BeautifulSoup(r.text, "html.parser")
    results: List[Dict[str, str]] = []
    for res in soup.select("div.result")[: max_results * 2]:
        a = res.select_one("a.result__a")
        snip = res.select_one("a.result__snippet, div.result__snippet")
        if not a:
            continue
        results.append(
            {
                "title": a.get_text(strip=True),
                "url": a.get("href", ""),
                "snippet": snip.get_text(strip=True) if snip else "",
            }
        )
        if len(results) >= max_results:
            break
    return json.dumps(results, indent=2)


# ---------------------------------------------------------------------------
# Fetch and extract text from a URL
# ---------------------------------------------------------------------------
def fetch_url(
    url: Annotated[str, "URL to download"],
    max_chars: Annotated[int, "Truncate body to this many chars"] = 6000,
) -> str:
    """Download a web page and return its visible text (truncated)."""
    headers = {"User-Agent": "Mozilla/5.0 (AutoGen Research Bot)"}
    try:
        r = httpx.get(url, headers=headers, timeout=20.0, follow_redirects=True)
        r.raise_for_status()
    except Exception as e:
        return f"ERROR fetching {url}: {e}"

    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Persistent memory using SQLite
# ---------------------------------------------------------------------------
def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(MEMORY_DB)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS notes(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT,
                created_at TEXT NOT NULL
           )"""
    )
    return conn


def remember(
    topic: Annotated[str, "Short label for the note"],
    content: Annotated[str, "The information to remember"],
    source: Annotated[str, "Where it came from (URL or 'reasoning')"] = "",
) -> str:
    """Save a research note to persistent memory."""
    with _conn() as c:
        c.execute(
            "INSERT INTO notes(topic, content, source, created_at) VALUES (?,?,?,?)",
            (topic, content, source, datetime.now(timezone.utc).isoformat()),
        )
    return f"Stored note about '{topic}'."


def recall(
    topic: Annotated[str, "Topic substring to search for"],
    limit: Annotated[int, "Max notes to return"] = 10,
) -> str:
    """Retrieve previously saved notes whose topic contains the substring."""
    with _conn() as c:
        rows = c.execute(
            "SELECT topic, content, source, created_at "
            "FROM notes WHERE topic LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{topic}%", limit),
        ).fetchall()
    if not rows:
        return "(no matching notes)"
    return json.dumps(
        [
            {"topic": t, "content": c, "source": s, "created_at": ts}
            for (t, c, s, ts) in rows
        ],
        indent=2,
    )


# ---------------------------------------------------------------------------
# Write the final report
# ---------------------------------------------------------------------------
def save_report(
    title: Annotated[str, "Report title"],
    markdown_body: Annotated[str, "Full report in markdown"],
) -> str:
    """Persist the final markdown report to the output folder and return its path."""
    safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in title)
    safe = safe.strip().replace(" ", "_")[:80] or "report"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{safe}_{stamp}.md"
    header = f"# {title}\n\n_Generated {datetime.now(timezone.utc).isoformat()}_\n\n"
    path.write_text(header + textwrap.dedent(markdown_body), encoding="utf-8")
    return str(path)
