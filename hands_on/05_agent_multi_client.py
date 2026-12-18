"""Give one LangChain agent tools from two local MCP servers."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.group import ClientGroup
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter

DOCS_SERVER_FILE = Path(__file__).with_name(name="docs.py")
LINKS_SERVER_FILE = Path(__file__).with_name(name="links.py")


async def main():
    load_dotenv()
    group = ClientGroup(
        clients={
            "guide": Client(transport=DOCS_SERVER_FILE),
            "links": Client(transport=LINKS_SERVER_FILE),
        }
    )

    async with MCPAdapter(target=group) as adapter:
        tools = await adapter.list_tools()
        print("Available tools:", [tool.name for tool in tools])

        model = init_chat_model(
            model="openai:gpt-6.3-astra",
            reasoning_effort="medium",
        )
        agent = create_agent(model=model, tools=tools)
        result = await agent.ainvoke(
            input={
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Use guide_search_docs to find the Python MCP overview "
                            "with the query 'python/langchain/mcp/index'. "
                            "Pass the URL it returns to links_host. "
                            "Give me the URL and the hostname."
                        ),
                    }
                ]
            }
        )

    print(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=main())
