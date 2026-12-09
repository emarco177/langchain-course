# MCP with LangChain

Ask a model which import connects an MCP server to a LangChain agent and it names a package that has been archived.
The eight files ask that one question. First the docs tools are functions in the agent's file, then they sit behind
an MCP server you write, then behind the docs server LangChain runs.

```mermaid
graph LR
    A["01 · tools in the agent's file"] --> B["02 to 05 · your own MCP server"]
    B --> C["06 and 07 · servers LangChain runs"]
    C --> D["08 · the host decides what is sent"]
```

## Run

```bash
uv sync --locked
cp .env.example .env   # add OPENAI_API_KEY and LANGSMITH_API_KEY
uv run 01_local.py
```

Lesson 02 is a server, so running it alone just waits for a client. `uv run fastmcp list 02_server.py` starts it and
prints the tools it publishes. Lesson 05 needs it running in a second terminal:
`uv run fastmcp run 02_server.py --transport http --port 8000`.

`.mcp.json` gives the same servers to a coding agent such as Claude Code or the Deep Agents CLI.

## Traces

Every agent run sends one trace to the `mcp-lessons` project in LangSmith, named after its file. Lesson 03 sends
none, because it has no model.

- 01 and 04 show the same steps. In 04 each tool run has the server's name, mydocs, under mcp in its metadata.
- 08 shows a block step on the second task, where a tools step would be.

## Steps

| # | Commit | File | Strategy | Look for |
|---|---|---|---|---|
| 01 | 5f5cada | `01_local.py` | contrasting runs | `current: False` from memory, then `current: True` with the tools |
| 02 | 6d0bbd1 | `02_server.py` | build the server | fastmcp's list command, run on this file, prints `Tools (3)` |
| 03 | 89df2a0 | `03_client.py` | by hand first | `turns:   0` and `answer:  from langchain.mcp import MCPAdapter` |
| 04 | 6e09f94 | `04_agent.py` | peel: diff against 01 | `server:  mydocs, started from 02_server.py` and `current: True` |
| 05 | effa9e4 | `05_http.py` | one knob | `server:  mydocs, at http://127.0.0.1:8000/mcp` |
| 06 | dc51b04 | `06_managed.py` | one knob | `server:  Docs by LangChain, at https://docs.langchain.com/mcp` |
| 07 | 235aa00 | `07_servers.py` | composition | `server:  docs, ref` and four tools, each prefixed with its server |
| 08 | 8c296c5 | `08_gate.py` | contrasting inputs | `gated:   mydocs_save_note, docs_submit_feedback`, then `not sent` on the second task |
