"""Lecture 07. Run from hands_on with uv run 04_agent.py."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter

SERVER_FILE = Path(__file__).with_name(name="docs.py")


async def ask_docs(server_address):
    load_dotenv()
    async with MCPAdapter(target=server_address) as adapter:
        print("MCP client:", type(adapter.client).__name__)
        tools = await adapter.list_tools()
        for tool in tools:
            print("Available:", tool.name, "-", tool.description)
            print("LangChain tool:", type(tool).__name__, "Inputs:", tool.args)

        if not tools:
            raise RuntimeError("Check the available tool names.")

        model = init_chat_model(
            model="openai:gpt-6.3-astra",
            reasoning_effort="medium",
        )
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="Check the official documentation before answering.",
        )
        result = await agent.ainvoke(
            input={
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Which import lets create_agent use MCP tools with "
                            "LangChain's built-in Python integration? Link the guide."
                        ),
                    }
                ]
            }
        )

    for message in result["messages"]:
        if message.type == "ai":
            for call in message.tool_calls:
                print("Requested:", call["name"], call["args"])
        elif message.type == "tool":
            print("Returned:", message.name, message.status)
    print(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=SERVER_FILE))
