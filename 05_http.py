"""05 · HTTP: the same agent and the same server, reached at a URL.

Start the server in a second terminal first: `uv run fastmcp run 02_server.py --transport http --port 8000`

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

load_dotenv()


async def main():
    # Difference 1: a URL in place of a file path. This client no longer starts the server or owns it.
    # 02_server.py did not change: the transport is how the server is run, not what it publishes.
    target = "http://127.0.0.1:8000/mcp"
    async with MCPAdapter(target) as adapter:
        tools = await adapter.list_tools()
        agent = create_agent(
            "openai:gpt-6.2-sol",
            tools,
            system_prompt="You answer LangChain questions. Check the docs when you can.",
            name="05_http",  # what this run's trace is called in LangSmith
        )

        question = (
            "Which import gives a LangChain agent the tools of an MCP server today? Reply with the import line only."
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    messages = result["messages"]
    calls = [
        f"{call['name']}({', '.join(str(v) for v in call['args'].values())[:60]})"
        for m in messages
        if m.type == "ai"
        for call in m.tool_calls
    ]
    answer = messages[-1].text

    print(f"server:  {tools[0].metadata['mcp']['server']['name']}, at {target}")
    print(f"tools:   {', '.join(t.name for t in tools)}")
    print(f"calls:   {' | '.join(calls)}")
    print(f"turns:   {sum(m.type == 'ai' for m in messages)}")
    print(f"answer:  {answer}")
    print(f"current: {'langchain.mcp' in answer}")


if __name__ == "__main__":
    asyncio.run(main())
