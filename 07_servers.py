"""07 · Servers: one config, two servers LangChain runs: the docs and the API reference.

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

load_dotenv()

# The shape a coding agent reads from .mcp.json. A url means Streamable HTTP, a command would mean stdio.
SERVERS = {
    "mcpServers": {
        "docs": {"url": "https://docs.langchain.com/mcp"},
        "ref": {"url": "https://reference.langchain.com/mcp"},
    }
}


async def main():
    # Difference 1: a config in place of 06's URL. The adapter keeps one client per server.
    async with MCPAdapter(SERVERS) as adapter:
        # Difference 2: every tool name now starts with its server's name, so two servers can't collide.
        tools = [t for t in await adapter.list_tools() if t.name != "docs_submit_feedback"]
        agent = create_agent(
            "openai:gpt-6.2-sol",
            tools,
            system_prompt="You answer LangChain questions. Check the docs when you can.",
            name="07_servers",  # what this run's trace is called in LangSmith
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

    print(f"server:  {', '.join(sorted({t.name.split('_')[0] for t in tools}))}")
    print(f"tools:   {', '.join(t.name for t in tools)}")
    print(f"calls:   {' | '.join(calls)}")
    print(f"turns:   {sum(m.type == 'ai' for m in messages)}")
    print(f"answer:  {answer}")
    print(f"current: {'langchain.mcp' in answer}")


if __name__ == "__main__":
    asyncio.run(main())
