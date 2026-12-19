# Hands-on MCP with LangChain

Open this folder in a terminal. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync --locked`. The project selects Python 3.12. The first documentation lookup needs internet access. The model and hosted examples also need internet access. Model calls may incur charges.

The complete solution is here. To code along from scratch, use a **working copy**. For lesson 02, remove the FastMCP import and everything below `docs = load_docs()` in that copy of `docs.py`. Keep the loader. In lesson 03 add the import back and register both tools at the bottom of that same file. The branch includes a starting copy in `lesson02_starter`.

## 01 · Ask the question before adding MCP

Install [Deep Agents Code](https://docs.langchain.com/oss/deepagents/code/overview) separately. We used `uv tool install --python 3.14 deepagents-code`. Open an empty folder, start `dcode`, choose a model you can access and configure the provider privately. Leave the normal tools available. Reuse this question throughout the section.

> Which import lets create_agent use MCP tools with LangChain's built-in Python integration? Link the guide.

Find a tool call that opened a page. Compare its URL with the citation in the answer. An agent may answer correctly from memory, consult a different source or ask for permission. Look at your own run.

## 02 · Find a page, then read it

The supplied loader in `docs.py` downloads [LangChain’s Markdown export](https://docs.langchain.com/llms-full.txt). It builds a dictionary keyed by the source URL of each page. The first run saves `llms-full.txt` beside the script. To refresh, stop the server, remove that local cache file, and rerun. The export can change or omit pages.

Write `search_docs(query)` and `read_doc(url)`. Open `uv run python` in the project folder. Run the following lines in the interpreter. Leave a blank line after each loop.

```python
from docs import search_docs, read_doc

for url in search_docs(query="python/langchain/mcp"):
    print(url)

guide = read_doc(url="https://docs.langchain.com/oss/python/langchain/mcp/index")
for line in guide.splitlines():
    if "import MCPAdapter" in line:
        print(line)

```

Search matches a substring of an address, ignoring case. A blank query matches every address, so choose a specific path. Read takes an exact returned address and returns cached Markdown. It never fetches a URL from the caller. If the example changes, choose a URL from your results and inspect the page. Exit Python before continuing.

## 03 · Make the same file an MCP server

Put `from fastmcp import FastMCP` with the other imports in `docs.py`. Add these lines below the two functions.

```python
server = FastMCP(name="mydocs")
server.tool(name_or_fn=search_docs)
server.tool(name_or_fn=read_doc)

if __name__ == "__main__":
    server.run(transport="stdio")
```

Pass the functions themselves so the server can call them later. Leave the loader private. Check the input fields with `uv run fastmcp list docs.py --input-schema`.

Run `uv run docs.py` and look for `mydocs` in the FastMCP startup banner. That name comes from `FastMCP(name="mydocs")`. FastMCP writes the banner to standard error (`stderr`), leaving standard output (`stdout`) for MCP messages. The server waits for a client to send a request on standard input. Stop it with Ctrl+C.

## 04 · Invoke both tools in Inspector

Install Node.js and npm. Run `uv run fastmcp dev inspector docs.py`. Open the local Inspector link privately. Connect and check the launch command on the Servers tab. FastMCP adds `--no-banner` when it starts the server through Inspector, so the startup banner you saw in the terminal is hidden for this run. You can keep the same `docs.py`.

Select Protocol → Tools. Inspect `tools/list`. Run `search_docs` with `python/langchain/mcp`. Copy the address ending in `/index` without quotes. Run `read_doc` with that URL. Find each `tools/call` in the activity. Stop Inspector after testing.

## 05 · Connect Deep Agents Code

Review `.mcp.json.example`. In a fresh project copy with no existing configuration, copy it to `.mcp.json`. From that same directory, launch `dcode`. Check the startup command before trusting the project. It should run `uv run docs.py`. Look for two tools and ask the original question. The recording used GPT-6.3 Astra with high reasoning. Your model may choose other tools or pages.

## 06 · Make the choice in Python

Run `uv run 03_client.py`. When the program pauses, paste an exact address from the printed list. No model key is needed. To repeat the recording in a shell with tee and grep, run

```sh
uv run python -u 03_client.py | tee page.txt
grep 'from langchain.mcp import' page.txt
```

The second command runs after you choose a page and the client exits. Inspect the saved Markdown if the import changes.

## 07A · Let the model choose

Copy `.env.example` to `.env` if needed and set `OPENAI_API_KEY` privately. The complete agent lives in [04_agent.py](04_agent.py), following [03_client.py](03_client.py). The example uses `openai:gpt-6.3-astra` with `reasoning_effort="medium"`. The agent receives every tool returned by `adapter.list_tools()`. Use a model you have access to and adjust the reasoning option if necessary. Run `uv run 04_agent.py`. Compare **Available** (the tools discovered), **Requested** (the model’s choices and arguments), and **Returned** (the results and their status). Check the cited guide. The adapter displayed a beta warning in our recording.

Optional tracing requires `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true`. Traces may include prompts, tool arguments and results. Use public examples.

## 07B · Give one agent tools from two servers

Run `uv run 05_agent_multi_client.py` from `hands_on` with the same environment as 07A. The [two-server example](05_agent_multi_client.py) starts both local servers over stdio.

1. FastMCP’s [ClientGroup](https://github.com/PrefectHQ/fastmcp/blob/v4.2.0/fastmcp_slim/fastmcp/client/group.py#L48-L67) takes a dictionary of named clients. The `guide` client launches [docs.py](docs.py) and the `links` client launches [links.py](links.py). Each has its own session.
2. LangChain’s [MCPAdapter](https://github.com/langchain-ai/langchain/blob/langchain==1.5.2/libs/langchain_v1/langchain/mcp/adapter.py#L189-L191) accepts the group as its `target`. Calling [adapter.list_tools()](https://github.com/langchain-ai/langchain/blob/langchain==1.5.2/libs/langchain_v1/langchain/mcp/adapter.py#L239-L241) gives the agent all three LangChain tools.
3. Follow the URL in the trace. `guide_search_docs` finds the Python MCP overview. The agent passes that URL to `links_host`, which extracts the hostname locally. The agent can answer without calling `guide_read_doc`.

| Input to host | Output |
| --- | --- |
| `https://docs.langchain.com/oss/python/langchain/mcp/index` | `docs.langchain.com` |

With tracing enabled, open the run in LangSmith and compare the first tool’s output to the second tool’s input. The recorded run had three model calls and two tool calls. Your run may vary as the model and docs change.

## 08 · Mix HTTP and stdio

Video 08 uses two consecutive examples. Keep [05_agent_multi_client.py](05_agent_multi_client.py) from 07B as your working reference. [06_mixed.py](06_mixed.py) is the finished two-server agent. [07_shared_clients.py](07_shared_clients.py) shows two clients sharing the docs server after the agent exits.

Open two terminals in `hands_on`. Use the same model setup as 07A for the agent. The shared-client example runs without a model key.

### Terminal 1 · Start the docs server once

```sh
uv run fastmcp run docs.py --transport http --host 127.0.0.1 --port 8000
```

Leave this process running. FastMCP imports the server from [docs.py](docs.py). The stdio entry point still works when you launch that file directly.

### Terminal 2 · Run the mixed agent

```sh
uv run 06_mixed.py
```

Compare the two clients with 07B. The `guide` client now gets `http://127.0.0.1:8000/mcp` instead of a file path. The `links` client still starts [links.py](links.py) over stdio. One `ClientGroup` supplies both to the same `MCPAdapter`.

Follow the URL from the result of `guide_search_docs` to the input of `links_host`. Look for the hostname `docs.langchain.com` in the answer. The exact messages may vary.

### Terminal 2 · Share the running server

```sh
uv run 07_shared_clients.py
```

Two clients search concurrently for the MCP and tools pages. Check for two page URLs and new requests in terminal 1. Stop the server with Ctrl+C when you finish, or keep it running for lesson 09.

## 09 · Reuse the address in Claude Code

Use [Claude Code](https://code.claude.com/docs/en/mcp) in a clean folder without an existing mydocs connection. Authenticate before recording or sharing your screen.

```sh
claude mcp add --scope local --transport http mydocs http://127.0.0.1:8000/mcp
claude mcp get mydocs
claude
```

Ask the original question and inspect the tool activity. The recording used `claude -p` to ask once and allowed the two reviewed course tools. The file `calls.txt` shown on screen is an extract of the actual session for review. Claude does not create it automatically. You can inspect the calls in the interactive session instead.

Exit Claude Code. Remove only the connection you created with `claude mcp remove mydocs --scope local`. Stop terminal one with Ctrl+C.

## 10 · Plan a shared endpoint

A teammate’s loopback address points to their own machine. Identify what runs with the server, how each instance gets the documentation, and how clients authenticate. Review [FastMCP HTTP deployment](https://gofastmcp.com/docs/deployment/http) and [Cloud Run services](https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run). The example domain in this lesson is a placeholder. No cloud deployment is required.

## 11 · Use LangChain’s hosted service

Use `https://docs.langchain.com/mcp` as the remote server URL in your coding agent or MCP Inspector. Inspect the available tools before running them. You can use this hosted service with the local docs server stopped.

To try the same endpoint from Python, open a working copy of [04_agent.py](04_agent.py). Change the last line to the following and run the copy with your model credentials.

```python
    asyncio.run(main=ask_docs(server_address="https://docs.langchain.com/mcp"))
```

The agent receives every tool the service exposes, including any tools that submit feedback. Compare its answer with the [Python guide](https://docs.langchain.com/oss/python/langchain/mcp/tools#use-mcp-tools-in-an-agent).
