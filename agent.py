import dotenv
from langchain_groq import ChatGroq
# from langchain_agents import create_agent
# from langchain_tavily import TavilySearch
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

dotenv.load_dotenv()

Human_message = HumanMessage(content="what is the CAPITAL OF GREENLAND?")


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0.7,
        max_tokens=1024,
    )

        self.messages = [
            SystemMessage(content="Answer the given questions, and use the provided tools whenever needed. provide concise answers."),
        ]


    def chat_loop(self):
        while True:
            user_input = input(
                'Ask something (type "q" to terminate): ').strip().lower()

            if user_input == 'q':
                print('Good Luck')
                break

            self.messages.append(HumanMessage(content=user_input))

            response = self.llm.invoke(self.messages)

            return response






def main():
    agent = Agent()
    response = agent.chat_loop()
    print(response)



if __name__ == "__main__":
    main()


