"""02 · Server: the same three functions, published over MCP.

Needs no API key. Lessons 03, 04 and 08 start this file themselves.
"""

from pathlib import Path

import httpx
from fastmcp import FastMCP  # the fastmcp package, not the official SDK's mcp.server

mcp = FastMCP("mydocs")


# The name, the docstring and the parameter hints become what the server publishes. The body never leaves it.
# A plain return value is published wrapped, as {"result": ...}.
# The annotation is a hint: the server describing its own tool. Acting on it is up to the host (lesson 08).
@mcp.tool(annotations={"readOnlyHint": True})
def search_docs(query: str) -> str:
    """Search the LangChain Python docs index. Returns the best matching pages as markdown links."""
    # LangChain's own index of its Python docs: one markdown link per page.
    index = httpx.get("https://docs.langchain.com/_llms/agent-runtime/build/python.txt", timeout=30).text
    words = query.lower().split()
    links = [line for line in index.splitlines() if "](" in line]
    ranked = sorted(links, key=lambda line: -sum(word in line.lower() for word in words))
    return "\n".join(ranked[:5])


@mcp.tool(annotations={"readOnlyHint": True})
def read_doc(url: str) -> str:
    """Read one docs page as markdown. Pass a URL returned by search_docs."""
    if not url.startswith("https://docs.langchain.com/"):
        return "Refused: this tool only reads docs.langchain.com."
    return httpx.get(url, timeout=30, follow_redirects=True).text[:12000]


@mcp.tool(annotations={"readOnlyHint": False})
def save_note(text: str) -> str:
    """Save a note for the team in notes.md. This writes to disk."""
    Path("notes.md").write_text(text)
    return "saved to notes.md"


if __name__ == "__main__":
    # stdio: whoever starts this file writes requests to its stdin and reads replies from its stdout.
    # Run it alone and it just waits: nothing is on the other end.
    # The fastmcp CLI imports `mcp` and skips this block, which is how lesson 05 serves the same file over HTTP.
    mcp.run(transport="stdio", show_banner=False)
