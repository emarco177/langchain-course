"""Run two clients against the same HTTP server after the agent exits."""

import asyncio

from fastmcp import Client

DOCS_URL = "http://127.0.0.1:8000/mcp"


async def search(query: str) -> str:
    async with Client(transport=DOCS_URL) as client:
        result = await client.call_tool(name="search_docs", arguments={"query": query})
        if not result.data:
            raise LookupError(f"No documentation page matched {query!r}")
        return result.data[0]


async def main():
    pages = await asyncio.gather(
        search(query="python/langchain/mcp/index"),
        search(query="python/langchain/tools"),
    )
    print(*pages, sep="\n")


if __name__ == "__main__":
    asyncio.run(main=main())
