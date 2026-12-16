"""Connect to LangChain's hosted documentation service."""

import asyncio
from importlib import import_module

# A numbered module cannot appear in a regular Python import statement.
ask_docs = import_module(name="04_agent").ask_docs

HOSTED_SERVER = "https://docs.langchain.com/mcp"
LOOKUP_TOOLS = {
    "search_docs_by_lang_chain",
    "query_docs_filesystem_docs_by_lang_chain",
}

if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=HOSTED_SERVER, allowed_names=LOOKUP_TOOLS))
