import datetime
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

load_dotenv()

# 1. Tools: Safe (auto-runs) vs. Sensitive (pauses with interrupt())
@tool
def get_current_time() -> str:
    """Returns the current local date and time. Safe to run without approval."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Sends an email to a recipient. Requires human approval before executing."""
    decision = interrupt({
        "action": "send_email",
        "recipient": recipient,
        "subject": subject,
        "body": body,
    })

    if decision == "y":
        return f"Email successfully sent to {recipient} with subject '{subject}'."
    return "Email cancelled: rejected by human user."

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

# Helper to export the visual node diagram
def save_graph_visual(app, filename="session5_graph.png"):
    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        with open(filename, "wb") as f:
            f.write(png_bytes)
        print(f"[Visual] Graph diagram saved to '{filename}' (double-click in PyCharm to view).")
    except Exception as e:
        print(f"[Visual] PNG export unavailable ({e}). Printing ASCII graph:\n")
        print(app.get_graph().draw_ascii())

# Helper to stream updates safely
def run_stream(app, graph_input, config):
    for event in app.stream(graph_input, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if not isinstance(node_output, dict):
                continue
            last_msg = node_output["messages"][-1]
            if node_name == "chatbot" and getattr(last_msg, "tool_calls", None):
                for tc in last_msg.tool_calls:
                    print(f"  [Agent Decision] Calling tool: {tc['name']}({tc['args']})")
            elif node_name == "chatbot":
                print(f"Gemini: {last_msg.content}")
            elif node_name == "tools":
                print(f"  [Tool Output] {last_msg.content}")

# Helper to handle dynamic interrupt() payloads
def handle_pending_interrupts(app, config):
    snapshot = app.get_state(config)
    while snapshot.next:
        interrupt_info = snapshot.tasks[0].interrupts[0].value
        print(f"\n[APPROVAL REQUIRED] {interrupt_info}")
        choice = input("Approve this action? (y/n): ").strip().lower()

        run_stream(app, Command(resume=choice), config)
        snapshot = app.get_state(config)

# Helper for Time-Travel Debugging
def show_history_and_rewind(app, config):
    history = list(app.get_state_history(config))
    print("\n--- Checkpoint History (Newest -> Oldest) ---")
    for idx, state in enumerate(history):
        cp_id = state.config["configurable"]["checkpoint_id"]
        msg_count = len(state.values.get("messages", []))
        next_node = state.next if state.next else "END"
        print(f"[{idx}] checkpoint_id={cp_id} | messages={msg_count} | next={next_node}")

    pick = input("\nEnter index number to rewind to (or press Enter to cancel): ").strip()
    if pick.isdigit() and 0 <= int(pick) < len(history):
        chosen = history[int(pick)]
        print(f"Rewound to checkpoint [{pick}]! Continue chatting from this point.\n")
        return chosen.config
    return config

# 4. Run Session 5 Agent
if __name__ == "__main__":
    thread_id = input("Enter thread ID (e.g., session-5): ").strip() or "session-5"
    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string("chat_memory.sqlite") as checkpointer:
        app = graph_builder.compile(checkpointer=checkpointer)

        # Generate and save the visual node diagram on startup
        save_graph_visual(app, "session5_graph.png")

        # Recover any pending interrupt from a previous run
        existing_state = app.get_state(config)
        if existing_state.values:
            print(f"\n[Loaded thread '{thread_id}' with {len(existing_state.values['messages'])} saved messages]")
            handle_pending_interrupts(app, config)

        print("Commands: '/history' to inspect/rewind checkpoints, 'quit' to exit.\n")
        while True:
            user_text = input("You: ").strip()
            if user_text.lower() in {"quit", "exit"}:
                break
            if user_text.lower() == "/history":
                config = show_history_and_rewind(app, config)
                continue

            run_stream(app, {"messages": [HumanMessage(content=user_text)]}, config)
            handle_pending_interrupts(app, config)
