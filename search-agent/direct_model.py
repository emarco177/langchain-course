from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from tavily import TavilyClient 


load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

search = TavilySearch(max_results=5)

question = "What are the main features of LangChain agents?"
search_results = search.invoke({"query": question})

prompt = f"""
Answer the question using the search results below.

Question:
{question}

Search results:
{search_results}
"""

response = model.invoke(prompt)


print(response.content)
