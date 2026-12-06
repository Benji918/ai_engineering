import dotenv
from langchain_groq import ChatGroq
# from langchain_agents import create_agent
# from langchain_tavily import TavilySearch
# from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

dotenv.load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.7,
    max_tokens=1024,
)


def main():
    response = llm.invoke('Hello, how are you?')
    print(response)



if __name__ == "__main__":
    main()


