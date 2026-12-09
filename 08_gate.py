"""08 · Gate: the host reads each server's hints and sends only calls to tools marked read-only.

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter
from langchain.messages import ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

load_dotenv()

SERVERS = {
    "mcpServers": {
        "mydocs": {"command": "uv", "args": ["run", "--directory", str(Path(__file__).parent), "02_server.py"]},
        "docs": {"url": "https://docs.langchain.com/mcp"},
    }
}


async def main():
    async with MCPAdapter(SERVERS) as adapter:
        # Difference 1: nothing is filtered out by name any more. Each server's own hint decides.
        tools = await adapter.list_tools()
        # A tool that isn't marked read-only is not sent, and neither is a tool with no hint.
        # A hint is the server's own word, so it is worth what the server is.
        gated = [
            t.name for t in tools if not (t.metadata["mcp"]["tool"].get("annotations") or {}).get("read_only_hint")
        ]
        model = init_chat_model("openai:gpt-6.2-sol").bind_tools(tools)

        async def call_model(state: MessagesState):
            system = {"role": "system", "content": "You answer LangChain questions. Check the docs when you can."}
            return {"messages": [await model.ainvoke([system, *state["messages"]])]}

        def block(state: MessagesState):
            # The model gets a refusal as its tool result. No tools/call is sent to any server.
            held = "NOT SENT: this host only runs tools that a server marks read-only."
            skipped = "NOT SENT: asked for together with a tool this host won't run."
            calls = state["messages"][-1].tool_calls
            return {
                "messages": [ToolMessage(held if c["name"] in gated else skipped, tool_call_id=c["id"]) for c in calls]
            }

        def route(state: MessagesState):
            calls = state["messages"][-1].tool_calls
            if not calls:
                return END
            return "block" if any(c["name"] in gated for c in calls) else "tools"

        # Difference 2: create_agent is gone. The loop is ours, so the gate sits between the model and the tools.
        graph = StateGraph(MessagesState)
        graph.add_node("model", call_model)
        graph.add_node("tools", ToolNode(tools))
        graph.add_node("block", block)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", route, ["tools", "block", END])
        graph.add_edge("tools", "model")
        graph.add_edge("block", "model")
        desk = graph.compile(name="08_gate")  # what each run's trace is called in LangSmith

        print(f"server:  {', '.join(sorted({t.name.split('_')[0] for t in tools}))}")
        print(f"tools:   {', '.join(t.name for t in tools)}")
        print(f"gated:   {', '.join(gated)}")

        for task in [
            "Which import gives a LangChain agent the tools of an MCP server today? Reply with the import line only.",
            "Save this note for the team: MCP support now ships inside LangChain.",
        ]:
            messages = (await desk.ainvoke({"messages": [{"role": "user", "content": task}]}))["messages"]
            results = {m.tool_call_id: m.text for m in messages if m.type == "tool"}
            calls = [
                f"{call['name']} -> {'not sent' if results[call['id']].startswith('NOT SENT') else 'sent'}"
                for m in messages
                if m.type == "ai"
                for call in m.tool_calls
            ]
            print(f"\ntask:    {task}")
            print(f"calls:   {' | '.join(calls)}")
            print(f"turns:   {sum(m.type == 'ai' for m in messages)}")
            print(f"answer:  {messages[-1].text}")


if __name__ == "__main__":
    asyncio.run(main())
