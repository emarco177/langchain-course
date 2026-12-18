"""A second local MCP server. Extract a hostname without fetching the page."""

from urllib.parse import urlsplit

from fastmcp import FastMCP

server = FastMCP(name="links")


@server.tool()
def host(url: str) -> str:
    """Return the hostname of an absolute documentation URL."""
    hostname = urlsplit(url=url).hostname
    if not hostname:
        raise ValueError("Pass an absolute URL with a hostname.")
    return hostname


if __name__ == "__main__":
    server.run(transport="stdio")
