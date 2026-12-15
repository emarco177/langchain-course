"""Connect to the server running in a separate process."""

import asyncio

from agent import ask_docs

LOCAL_SERVER = "http://127.0.0.1:8000/mcp"

if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=LOCAL_SERVER))
