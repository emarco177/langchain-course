"""Let a LangChain agent use the local server."""

import asyncio
from pathlib import Path

from agent import ask_docs

SERVER_FILE = Path(__file__).with_name(name="docs.py")

if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=SERVER_FILE))
