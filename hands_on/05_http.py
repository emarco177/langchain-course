"""Connect to the server running in a separate process."""

import asyncio
from importlib import import_module

# A numbered module cannot appear in a regular Python import statement.
ask_docs = import_module(name="04_agent").ask_docs

LOCAL_SERVER = "http://127.0.0.1:8000/mcp"

if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=LOCAL_SERVER))
