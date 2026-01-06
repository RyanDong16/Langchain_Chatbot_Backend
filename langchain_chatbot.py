# in folder Workshops/AI-Agent type in to run backend: python -m uvicorn api:app --reload

import os
from dotenv import load_dotenv

load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    raise ValueError("❌ GOOGLE_API_KEY not found")

print("✅ API key is set up!")

# Import statements - these bring in the tools we need
# Helps with type hints
from typing import Annotated
# Helps us define data structures
from typing_extensions import TypedDict

# The main graph components
from langgraph.graph import StateGraph, START, END
# Handles message management
from langgraph.graph.message import add_messages
# Connects to AI models
from langchain.chat_models import init_chat_model

print("✅ All tools imported successfully!")

# Define what our chatbot will remember
class State(TypedDict):
    # This stores all the messages in our conversation
    # The `add_messages` part tells LangGraph to add new messages to the list
    # instead of replacing the whole list
    messages: Annotated[list, add_messages]

print("✅ State structure defined!")
print("Our chatbot will remember: messages in the conversation")

# Connect to Google's Gemini AI model
# "gemini-2.0-flash" is a fast and capable version of Google's AI
llm = init_chat_model("google_genai:gemini-2.0-flash")

print("✅ Connected to Gemini AI!")
print("Model: gemini-2.0-flash")

# This function is the "brain" of our chatbot
def chatbot(state: State):
    """
    This function takes the conversation history and generates a response.

    How it works:
    1. Takes all the messages from the conversation so far
    2. Sends them to the AI model (Gemini)
    3. Gets back a response
    4. Returns the response in the format LangGraph expects
    """
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

print("✅ Chatbot function created!")
print("This function will process messages and generate AI responses.")

# Step 1: Create a graph builder
graph_builder = StateGraph(State)

# Step 2: Add our chatbot function as a "node" in the graph
# The first part ("chatbot") is just a name we give it
# The second part (chatbot) is our actual function
graph_builder.add_node("chatbot", chatbot)

# Step 3: Define the flow: START → chatbot → END
# When conversation starts, go to chatbot
graph_builder.add_edge(START, "chatbot")
# After chatbot responds, end this turn
graph_builder.add_edge("chatbot", END)

# Step 4: Build the final graph
graph = graph_builder.compile()

print("✅ Conversation graph built!")
print("Flow: START → chatbot function → END")

# Function to send a message and get a response
def send_message(user_input: str):
    """
    Send a message to the chatbot and display the response.
    """
    print(f"User: {user_input}")

    # Send the message through our graph
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        for value in event.values():
            response = value["messages"][-1].content
            print(f"Assistant: {response}")
    print("-" * 50)  # Separator line

# Test with a simple message
# send_message("Why should I become an AI Engineer today")


# Interactive chat session
print("🤖 Welcome to your chatbot!")
print("Type your messages below. Type 'quit' to exit.")
print("=" * 50)

# Initialize conversation memory
state = {"messages": []}

try:
    while True:
        # Get user input
        user_input = input("\nYou: ")

        # Check if user wants to quit
        if user_input.lower() in ["quit", "exit", "q", "bye"]:
            print("Chatbot: Goodbye! Thanks for chatting! 👋")
            break
        
        # Add user message to memory
        state["messages"].append(
            {"role": "user", "content": user_input}
        )
        
        # Run the graph with the full conversation state
        for event in graph.stream(state):
            for value in event.values():
                assistant_message = value["messages"][-1]

                # Print assistant reply
                print(f"Chatbot: {assistant_message.content}")

                # Add assistant reply to memory
                state["messages"].append(assistant_message)

        # Send message to chatbot (no conversation memory)
        #print("Chatbot: ", end="")
        #for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        #    for value in event.values():
        #       response = value["messages"][-1].content
        #        print(response)

except KeyboardInterrupt:
    print("\n\nChatbot: Goodbye! Thanks for chatting! 👋")
#except: (old, no conversation memory)
#    print("\n\nNote: Interactive input might not work in all environments.")
#    print("If you see this message, try using the send_message() function instead!")
except Exception as e:
    print("\n\nNote: Interactive input might not work in all environments.")
    print("Error:", e)
