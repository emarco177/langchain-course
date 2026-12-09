"""04 · Agent: the agent from 01, with its tools coming from the server.

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

load_dotenv()


async def main():
    target = Path(__file__).with_name("02_server.py")
    # Difference 1: no @tool functions in this file. The adapter is the MCP client of 03,
    # and the agent runs inside its block, because the block owns the connection.
    async with MCPAdapter(target) as adapter:
        # Difference 2: tools/list returns MCP tools, and the adapter wraps each one as a LangChain tool.
        tools = await adapter.list_tools()
        agent = create_agent(
            "openai:gpt-6.2-sol",
            tools,
            system_prompt="You answer LangChain questions. Check the docs when you can.",
            name="04_agent",  # what this run's trace is called in LangSmith
        )

        question = (
            "Which import gives a LangChain agent the tools of an MCP server today? Reply with the import line only."
        )
        # Difference 3: the model still only asks. Running a tool is now a tools/call to the server.
        result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    messages = result["messages"]
    calls = [
        f"{call['name']}({', '.join(str(v) for v in call['args'].values())[:60]})"
        for m in messages
        if m.type == "ai"
        for call in m.tool_calls
    ]
    answer = messages[-1].text

    print(f"server:  {tools[0].metadata['mcp']['server']['name']}, started from {target.name}")
    print(f"tools:   {', '.join(t.name for t in tools)}")
    print(f"calls:   {' | '.join(calls)}")
    print(f"turns:   {sum(m.type == 'ai' for m in messages)}")
    print(f"answer:  {answer}")
    print(f"current: {'langchain.mcp' in answer}")


if __name__ == "__main__":
    asyncio.run(main())
