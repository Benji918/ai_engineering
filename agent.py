import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
# from langchain_tavily import TavilySearch
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

dotenv.load_dotenv()

Human_message = HumanMessage(content="what is the CAPITAL OF GREENLAND?")

def get_weather(city):
    '''get the weather of a city. 
      Args:
        city: a city name
    '''
    print(f"Getting weather for {city}...")
    return {'city': city, 'weather': 'sunny, 22C'}

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0.7,
        max_tokens=1024,
        )

        self.messages = [
            SystemMessage(content="Answer the given questions, and provide concise answers."),
        ]

        self.agent = create_agent(model=self.llm, 
                                  tools=[get_weather],
                                  system_prompt="You are a helpful assistant that can answer questions and provide information " \
                                  "using the available tools.")


    def chat_loop(self):
        while True:
            user_input = input(
                'Ask something (type "q" to terminate): ').strip().lower()

            if user_input == 'q':
                print('Good Luck')
                break

            self.messages.append(HumanMessage(content=user_input))

            response = self.agent.invoke({"messages": self.messages})

            self.messages.append(response['messages'][-1])
            print(response['messages'][-1].content)

            return response






def main():
    agent = Agent()
    response = agent.chat_loop()
    print(response)



if __name__ == "__main__":
    main()


