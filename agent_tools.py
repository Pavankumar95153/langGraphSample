from datetime import datetime
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode,tools_condition


#Load GoogleAPI KeyError
load_dotenv()

#Define custom tools

@tool
def get_current_time()->str:
    """Returns the current local date and time. Use when the user asks what time or date it is."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def multiply_number(a:float,b:float) ->float:
    """Multiplies two numbers together. Always use this tool for multiplication."""
    return a*b

tools = [get_current_time,multiply_number]

#initialize Gemini model from Google AI studio
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5)

llm_with_tools = llm.bind_tools(tools)

#Define GraphState (how the chatbot tracks the conversation)
class Agent_tools(TypedDict):
    messages: Annotated[list,add_messages]

#Create the Chatbot Node (takes current state -> calls Gemini -> returns reply)
def chatBot_node(state:Agent_tools):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages":[response]}

#Build and compile Graph with tool loop
builder = StateGraph(Agent_tools)
builder.add_node("chatbot",chatBot_node)
builder.add_node("tools",ToolNode(tools))

builder.add_edge(START,"chatbot")
builder.add_conditional_edges("chatbot",tools_condition)
builder.add_edge("tools","chatbot")

memory = MemorySaver()
app = builder.compile(checkpointer=memory)

#Run interactive loop with step visibility
if __name__ == "__main__":
    config = {"configurable":{
        "thread_id":"agent-session-1"
    }}
    print("Gemini Tool Agent ready! Ask for the time or multiply two numbers. Type 'quit' to exit.\n")
    while True:
        userInput = input("you: ")
        if userInput.strip().lower() in {"quit","exit"}:
            print("GoodBye!")
            break

        for event in app.stream(
                {"messages": [("user", userInput)]},
                config=config,
                stream_mode="updates"
        ):
            for node_name, node_output in event.items():
                last_msg = node_output["messages"][-1]
                if node_name == "chatbot" and getattr(last_msg, "tool_calls", None):
                    print(f"  [Agent Decision] Calling tool: {last_msg.tool_calls[0]['name']}...")
                elif node_name == "tools":
                    print(f"  [Tool Output] {last_msg.content}")
                elif node_name == "chatbot":
                    print(f"Gemini: {last_msg.content}\n")


