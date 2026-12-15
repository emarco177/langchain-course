"""Let a LangChain agent use the local server."""

import asyncio
from pathlib import Path

from agent import ask_docs

SERVER_FILE = Path(__file__).with_name("docs.py")

if __name__ == "__main__":
    asyncio.run(ask_docs(SERVER_FILE))
