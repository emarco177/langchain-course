"""03 · Client: connect, list the tools, call two of them. No model anywhere.

Needs no API key.
"""

import asyncio
from pathlib import Path

from fastmcp import Client


async def main():
    # A Path target means stdio: this client starts 02_server.py as a child process and owns it.
    target = Path(__file__).with_name("02_server.py")
    async with Client(target) as client:
        tools = await client.list_tools()  # tools/list
        search = {"query": "model context protocol mcp"}
        hits = await client.call_tool("search_docs", search)  # tools/call
        # .data is the reply already parsed. On the wire it is {"result": "..."} plus the same text as a block.
        page = {"url": hits.data.split("](")[1].split(")")[0]}
        doc = await client.call_tool("read_doc", page)  # tools/call
        server = client.server_info.name

    # No model reads the page here, so we pick the line ourselves.
    answer = next(line for line in doc.data.splitlines() if line.startswith("from langchain.mcp"))

    print(f"server:  {server}, started from {target.name}")
    print(f"tools:   {', '.join(t.name for t in tools)}")
    print(f"calls:   search_docs({search['query']}) | read_doc({page['url'][:60]})")
    print("turns:   0")  # no model replied, because there is no model
    print(f"answer:  {answer}")


if __name__ == "__main__":
    asyncio.run(main())
