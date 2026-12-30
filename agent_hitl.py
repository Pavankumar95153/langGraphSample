from datetime import datetime
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Load GOOGLE_API_KEY
load_dotenv()

# 2. Define Tools (Safe + Sensitive Action)
@tool
def get_current_time() -> str:
    """Returns the current local date and time. Use when the user asks what time or date it is."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Sends an email to a recipient. Use when the user asks to email someone."""
    # Simulated email send
    return f"Email successfully sent to {recipient} with subject '{subject}'."

tools = [get_current_time, send_email]

# 3. Initialize Gemini & Bind Tools
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7
)
llm_with_tools = llm.bind_tools(tools)

# 4. Define Graph State
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 5. Define Chatbot Node
def chatbot_node(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 6. Build Graph & Compile WITH Interrupt
builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

memory = MemorySaver()
app = builder.compile(
    checkpointer=memory,
    interrupt_before=["tools"]  # <-- Pauses before executing any tool!
)

# Helper function to print stream events cleanly
def run_stream(stream_input, config):
    for event in app.stream(stream_input, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            # Skip LangGraph's built-in "__interrupt__" pause event (its value is a tuple, not a dict)
            if not isinstance(node_output, dict) or "messages" not in node_output:
                continue

            last_msg = node_output["messages"][-1]
            if node_name == "chatbot" and getattr(last_msg, "tool_calls", None):
                call = last_msg.tool_calls[0]
                print(f"  [Paused] Gemini wants to run: {call['name']}({call['args']})")
            elif node_name == "tools":
                print(f"  [Tool Output] {last_msg.content}")
            elif node_name == "chatbot":
                print(f"Gemini: {last_msg.content}\n")


# 7. Interactive Chat Loop with Human Approval
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "hitl-session-1"}}
    print("Human-in-the-Loop Agent ready! Try asking to send an email or check the time.\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        # Step A: Start running the user's message (will pause if a tool is called)
        run_stream({"messages": [("user", user_input)]}, config)

        # Step B: Check if the graph paused before "tools"
        snapshot = app.get_state(config)
        if snapshot.next:
            choice = input("  >>> Approve this tool execution? (y/n): ").strip().lower()

            if choice == "y":
                # Resume from checkpoint by passing None
                run_stream(None, config)
            else:
                # Reject cleanly by adding a ToolMessage and resuming
                last_ai_msg = snapshot.values["messages"][-1]
                tool_call_id = last_ai_msg.tool_calls[0]["id"]
                cancel_msg = ToolMessage(
                    tool_call_id=tool_call_id,
                    content="Tool execution was rejected by the human user."
                )
                app.update_state(config, {"messages": [cancel_msg]}, as_node="tools")
                run_stream(None, config)
