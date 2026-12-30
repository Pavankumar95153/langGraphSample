from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# 1. Load GOOGLE_API_KEY from your .env file
load_dotenv()

# 2. Define the Graph State (how the chatbot tracks conversation history)
class ChatState(TypedDict):
    # add_messages tells LangGraph to append new messages rather than overwrite old ones
    messages: Annotated[list, add_messages]

# 3. Initialize the Gemini Chat Model from Google AI Studio
llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",  # Fast, free-tier friendly Gemini model
    temperature=0.7
)

# 4. Create the Chatbot Node (takes current state -> calls Gemini -> returns reply)
def chatbot_node(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 5. Build and Compile the Graph
builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# MemorySaver gives the chatbot short-term memory across turns
memory = MemorySaver()
app = builder.compile(checkpointer=memory)

# 6. Run an Interactive Terminal Chat Loop
if __name__ == "__main__":
    # A thread_id separates different chat sessions
    config = {"configurable": {"thread_id": "session-1"}}
    print("Gemini Chatbot ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        # Send the user's message into the graph
        result = app.invoke(
            {"messages": [("user", user_input)]},
            config=config
        )

        # Print the latest message (Gemini's reply)
        ai_message = result["messages"][-1]
        print(f"Gemini: {ai_message.content}\n")
