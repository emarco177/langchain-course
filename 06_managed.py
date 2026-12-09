"""06 · Managed: the same agent on the docs server that LangChain runs.

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

load_dotenv()


async def main():
    # Difference 1: one URL changed. LangChain wrote this server, deployed it and keeps its index fresh.
    target = "https://docs.langchain.com/mcp"
    async with MCPAdapter(target) as adapter:
        # Difference 2: other tool names and schemas than ours. The agent code is the same, because tools/list
        # tells the model what is there. submit_feedback writes to LangChain's docs team: it waits for lesson 08.
        tools = [t for t in await adapter.list_tools() if t.name != "submit_feedback"]
        agent = create_agent(
            "openai:gpt-6.2-sol",
            tools,
            system_prompt="You answer LangChain questions. Check the docs when you can.",
            name="06_managed",  # what this run's trace is called in LangSmith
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
