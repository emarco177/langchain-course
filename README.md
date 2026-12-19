# MCP with LangChain and Deep Agents Code

1. Open `lesson02_starter` in your editor. Run `uv sync --locked` inside that folder.
2. Open `docs.py` and write `search_docs` and `read_doc` below the loader. Run the Python examples in [the lesson guide](hands_on/README.md). The first import downloads the [LangChain documentation](https://docs.langchain.com/llms-full.txt).
3. Compare your two functions with [the Python solution](lesson02_solution/docs.py).
4. Keep working in your starter file for the FastMCP lecture. [The completed server](hands_on/docs.py) shows both tools registered.

For the client and agent lectures, open `hands_on` and run `uv sync --locked` there. Keep your API keys private.

## Which file should I open?

The numbers on Python examples follow the order you run them. A video can use an existing file or introduce more than one example. Video 08 starts from the two-server agent you built in 07B.

| Video | Open in `hands_on` | What changes |
| --- | --- | --- |
| 02–04 | [docs.py](hands_on/docs.py) | Write the functions, register them with FastMCP and test them in Inspector. |
| 05 | [.mcp.json.example](hands_on/.mcp.json.example) | Give Deep Agents Code the command to start the docs server. |
| 06 | [03_client.py](hands_on/03_client.py) | Choose a page and call the tools yourself. |
| 07A | [04_agent.py](hands_on/04_agent.py) | Let a LangChain agent choose tools from one server. |
| 07B | [05_agent_multi_client.py](hands_on/05_agent_multi_client.py) and [links.py](hands_on/links.py) | Connect the agent to two local servers over stdio. |
| 08, part 1 | [06_mixed.py](hands_on/06_mixed.py) | Connect to the docs server over HTTP and keep the links server on stdio. |
| 08, part 2 | [07_shared_clients.py](hands_on/07_shared_clients.py) | Run two Python clients against the same HTTP server. |

Follow the [run instructions](hands_on/README.md#08--mix-http-and-stdio) to start the server and run both examples.
