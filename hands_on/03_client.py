"""Use the tools in a fixed order and choose a guide by hand."""

import asyncio
from pathlib import Path

from fastmcp import Client

SERVER_FILE = Path(__file__).with_name(name="docs.py")


async def main():
    async with Client(transport=SERVER_FILE) as client:
        tools = await client.list_tools()
        for tool in tools:
            print(tool.name)

        search_result = await client.call_tool(
            name="search_docs", arguments={"query": "python/langchain/mcp"}
        )
        for url in search_result.data:
            print(url)

        guide_url = input("Paste a URL from the results: ").strip()
        page = await client.call_tool(name="read_doc", arguments={"url": guide_url})
        print(page.data)


if __name__ == "__main__":
    asyncio.run(main=main())
