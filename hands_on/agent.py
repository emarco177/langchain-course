"""Ask the same question with the tools discovered on a server."""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter

QUESTION = (
    "Which import lets create_agent use MCP tools with LangChain's "
    "built-in Python integration? Link the guide."
)


async def ask_docs(server_address, *, allowed_names=None):
    load_dotenv()
    async with MCPAdapter(target=server_address) as adapter:
        tools = await adapter.list_tools()
        for tool in tools:
            print("Available:", tool.name)

        if allowed_names is not None:
            tools = [tool for tool in tools if tool.name in allowed_names]
        if not tools:
            raise RuntimeError("Check the available tool names.")

        model = init_chat_model(model="openai:gpt-6.3-astra", reasoning_effort="high")
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="Check the official documentation before answering.",
        )
        result = await agent.ainvoke(
            input={"messages": [{"role": "user", "content": QUESTION}]}
        )

    for message in result["messages"]:
        if message.type == "tool":
            print("Returned:", message.name)
    print(result["messages"][-1].text)
