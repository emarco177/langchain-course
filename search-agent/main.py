from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

@tool
def search(query: str)-> str:
    """
    Tool that searches the web
    Args:
    query - the question that needs to be answered through web search
   Returns:
        The search result
    """
    print(f"Searching for{query}")
    return "Tokyo weather is sunny"



llm = ChatGoogleGenerativeAI()
tools = [search]
agent = create_agent(model=llm,tools=tools)








def main():
    print("Hellofrom Search-Agent")
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in Tokyo?")})
    print(result)

if __name__ == "__main__":
    main()

