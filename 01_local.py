"""01 · Local: one LangChain question answered from memory, then with docs tools in the agent's own file.

Needs OPENAI_API_KEY and LANGSMITH_API_KEY.
"""

import asyncio
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()


@tool
def search_docs(query: str) -> str:
    """Search the LangChain Python docs index. Returns the best matching pages as markdown links."""
    # LangChain's own index of its Python docs: one markdown link per page.
    index = httpx.get("https://docs.langchain.com/_llms/agent-runtime/build/python.txt", timeout=30).text
    words = query.lower().split()
    links = [line for line in index.splitlines() if "](" in line]
    ranked = sorted(links, key=lambda line: -sum(word in line.lower() for word in words))
    return "\n".join(ranked[:5])


@tool
def read_doc(url: str) -> str:
    """Read one docs page as markdown. Pass a URL returned by search_docs."""
    if not url.startswith("https://docs.langchain.com/"):
        return "Refused: this tool only reads docs.langchain.com."
    return httpx.get(url, timeout=30, follow_redirects=True).text[:12000]


@tool
def save_note(text: str) -> str:
    """Save a note for the team in notes.md. This writes to disk."""
    Path("notes.md").write_text(text)
    return "saved to notes.md"


async def main():
    question = "Which import gives a LangChain agent the tools of an MCP server today? Reply with the import line only."
    # Run 1 has no tools, so the answer comes from training data, and the library changed after that.
    # In run 2 the tools are Python objects in this process: they have no address another app could call.
    for tools in [[], [search_docs, read_doc, save_note]]:
        agent = create_agent(
            "openai:gpt-6.2-sol",
            tools,
            system_prompt="You answer LangChain questions. Check the docs when you can.",
            name="01_local",  # what this run's trace is called in LangSmith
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

        print("server:  none, the tools live in this file")
        print(f"tools:   {', '.join(t.name for t in tools) or 'none'}")
        print(f"calls:   {' | '.join(calls) or 'none'}")
        print(f"turns:   {sum(m.type == 'ai' for m in messages)}")  # model replies, the final answer included
        print(f"answer:  {answer}")
        print(f"current: {'langchain.mcp' in answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
