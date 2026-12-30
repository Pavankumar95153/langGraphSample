import datetime
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# 1. Tools (carried over from Sessions 2 & 3)
@tool
def get_current_time() -> str:
    """Returns the current local date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Sends an email to a recipient."""
    return f"Email successfully sent to {recipient} with subject '{subject}'."


tools = [get_current_time, send_email]


# 2. State & Model
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.3)
llm_with_tools = llm.bind_tools(tools)


def chatbot_node(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# 3. Graph Blueprint
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")


# Helper to process stream updates (same safety checks from Session 3)
def run_stream(app, graph_input, config):
    for event in app.stream(graph_input, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if not isinstance(node_output, dict):
                continue
            last_msg = node_output["messages"][-1]
            if node_name == "chatbot" and getattr(last_msg, "tool_calls", None):
                for tc in last_msg.tool_calls:
                    print(f"[Agent wants to call tool]: {tc['name']}({tc['args']})")
            elif node_name == "chatbot":
                print(f"Bot: {last_msg.content}")
            elif node_name == "tools":
                print(f"[Tool Output]: {last_msg.content}")


# Helper to handle HITL approval/rejection when paused before 'tools'
def handle_pending_approval(app, config):
    snapshot = app.get_state(config)
    while snapshot.next:
        last_msg = snapshot.values["messages"][-1]
        tool_call = last_msg.tool_calls[0]
        print(f"\n[PAUSED] Pending approval for: {tool_call['name']}({tool_call['args']})")
        choice = input("Approve execution? (y/n): ").strip().lower()

        if choice == "y":
            run_stream(app, None, config)
        else:
            rejection_msg = ToolMessage(
                tool_call_id=tool_call["id"],
                content="Action rejected by user.",
            )
            app.update_state(config, {"messages": [rejection_msg]}, as_node="tools")
            run_stream(app, None, config)

        snapshot = app.get_state(config)


# 4. Run with SQLite Persistence
if __name__ == "__main__":
    thread_id = input("Enter thread ID (e.g., user-1): ").strip() or "user-1"
    config = {"configurable": {"thread_id": thread_id}}

    # Opens/creates chat_memory.sqlite on disk
    with SqliteSaver.from_conn_string("chat_memory.sqlite") as checkpointer:
        app = graph_builder.compile(
            checkpointer=checkpointer,
            interrupt_before=["tools"],
        )

        # Check if this thread was already paused before a previous restart!
        existing_state = app.get_state(config)
        if existing_state.values:
            print(f"\n[Resumed thread '{thread_id}' with {len(existing_state.values['messages'])} saved messages]")
            handle_pending_approval(app, config)

        print("Type 'quit' to exit.\n")
        while True:
            user_text = input("You: ").strip()
            if user_text.lower() in {"quit", "exit"}:
                break

            run_stream(app, {"messages": [HumanMessage(content=user_text)]}, config)
            handle_pending_approval(app, config)
