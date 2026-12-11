import os
from dotenv import load_dotenv
from typing import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END


# Load Environment Variables
load_dotenv()

# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# Define State
class State(TypedDict):
    question: str
    code: str


# Generate Node
def generate(state):

    response = llm.invoke(
        f"Write Python code for: {state['question']}. Return only code."
    )

    return {"code": response.content}


# Error Checking Function
def check_error(state):

    if "Error" in state["code"] or "Traceback" in state["code"]:
        return "correct"

    return "end"


# Correction Node
def correct(state):

    response = llm.invoke(
        f"Correct this code and return only code:\n{state['code']}"
    )

    return {"code": response.content}


# Create Graph
graph = StateGraph(State)

graph.add_node("generate", generate)
graph.add_node("correct", correct)

graph.add_edge(START, "generate")

graph.add_conditional_edges(
    "generate",
    check_error,
    {
        "correct": "correct",
        "end": END
    }
)

graph.add_edge("correct", END)


# Compile Graph
agent = graph.compile()


# Get User Input
question = input("Enter your coding question: ")

# Execute Agent
result = agent.invoke({
    "question": question,
    "code": ""
})

# Display Final Code
print("\nFinal Code:")
print(result["code"])
