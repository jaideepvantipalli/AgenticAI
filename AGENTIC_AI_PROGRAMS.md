# Python Generative AI Lab Programs

## Requirements

Install the packages listed below using the Windows terminal:

```bash
pip install python-dotenv
pip install langchain
pip install langchain-community
pip install langchain-text-splitters
pip install langchain-huggingface
pip install langchain-groq
pip install langchain-chroma
pip install faiss-cpu
pip install sentence-transformers
```

## Programs

## Exercise 1: Campus Intent Classification Agent

```python
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Tools
def academic():
    return "Academic information selected."

def exam():
    return "Exam information selected."

def general():
    return "General information selected."

# Agent
def campus_agent(query):

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{
            "role": "user",
            "content": f"""Classify this query as Academic, Exam or General.
            Return only the category.
            Query: {query}"""
        }],
        temperature=0
    )

    intent = response.choices[0].message.content.strip().lower()

    print("Intent:", intent)

    if intent == "academic":
        return academic()
    elif intent == "exam":
        return exam()
    else:
        return general()

# Main
while True:
    query = input("\nEnter query (exit to stop): ")

    if query.lower() == "exit":
        break

    try:
        print("Response:", campus_agent(query))
    except Exception as e:
        print("Error:", e)
```

## Exercise 2: Math, Python Help and English Grammar Agent

```python
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# LLM Function
def ask_llm(prompt, query):

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# Tools
def math_tool(query):
    return ask_llm(
        "Solve the math problem with steps.",
        query
    )

def python_help(query):
    return ask_llm(
        "Explain the Python concept or syntax with an example.",
        query
    )

def english_grammar(query):
    return ask_llm(
        "Correct the grammar and provide the corrected sentence.",
        query
    )


# Tool Dictionary
tools = {
    "math": math_tool,
    "python_help": python_help,
    "english_grammar": english_grammar
}


# Agent
def run_agent(query):

    intent = ask_llm(
        """Classify the query as exactly one:
        math, python_help, english_grammar.
        Return only the category.""",
        query
    ).strip().lower()

    print("Intent:", intent)

    if intent not in tools:
        print("Unable to identify query category.")
        return

    print("Selected Tool:", intent)

    result = tools[intent](query)

    print("Response:", result)


# Main
while True:

    query = input("\nEnter query (exit to stop): ").strip()

    if query.lower() == "exit":
        break

    if query:
        try:
            run_agent(query)

        except Exception as e:
            print("Error:", e)
```

## Exercise 3: Basic RAG Using a Single Text Document

```python
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Load Document
loader = TextLoader("RAG/documents/syllabus.txt", encoding="utf-8")
documents = loader.load()

print("Documents Loaded:", len(documents))

# Split Documents
splitter = TokenTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Database
db = FAISS.from_documents(chunks, embeddings)

# Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the given context.
If unavailable, say "Information not found in the document."

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm | StrOutputParser()

# Main
while True:

    question = input("\nAsk Question (exit to stop): ")

    if question.lower().strip() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAnswer:", answer)

    print("\nReference Snippet:")
    for doc in docs:
        print(doc.page_content)
```

## Exercise 4: LangGraph Code Generation and Correction

```python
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
```

## Exercise 5: Campus RAG Using Multiple Text Documents

```python
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Load Multiple Documents
folder_path = "RAG/documents"
documents = []

for filename in os.listdir(folder_path):

    if filename.endswith(".txt"):

        loader = TextLoader(
            os.path.join(folder_path, filename),
            encoding="utf-8"
        )

        documents.extend(loader.load())

print("Documents Loaded:", len(documents))

# Split Documents
splitter = TokenTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.split_documents(documents)

print("Total Chunks:", len(chunks))

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Database
db = FAISS.from_documents(chunks, embeddings)

# Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# RAG Prompt
prompt = ChatPromptTemplate.from_template("""
You are a Campus Information Assistant.

Answer using only the provided campus document context.
Do not invent information.

If unavailable, say:
"Information not found in the provided documents."

Context:
{context}

Student Question:
{question}

Answer:
""")

chain = prompt | llm | StrOutputParser()

# Campus RAG Agent
def ask_campus_agent(question):

    docs = retriever.invoke(question)

    if not docs:
        print("No relevant documents found.")
        return

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nCampus RAG Answer:")
    print(answer)

    print("\nReference Snippets:")

    for i, doc in enumerate(docs, 1):

        print("\nReference", i)
        print("Source:", os.path.basename(doc.metadata["source"]))
        print("Content:", doc.page_content)

# Main
while True:

    question = input("\nAsk Campus Question (exit to stop): ")

    if question.lower().strip() == "exit":
        print("Campus RAG Agent stopped.")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    ask_campus_agent(question)
```

## Exercise 6: Research Agent and Refiner Agent

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Groq API using OpenAI-compatible SDK
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


# Research Agent
def research_agent(topic):

    prompt = f"""
    You are a Research Agent.

    Research the following topic:
    {topic}

    Generate 5 important bullet points.
    Keep them simple and clear.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# Refiner Agent
def refiner_agent(points):

    prompt = f"""
    You are a Refiner Agent.

    Convert these bullet points into
    a short, well-structured explanation.

    Use simple language.

    Research Points:
    {points}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# Main Function
def main():

    topic = input("Enter a topic: ")

    print("\nResearch Agent Working...")

    points = research_agent(topic)

    print("\n===== RESEARCH POINTS =====")
    print(points)

    print("\nRefiner Agent Working...")

    answer = refiner_agent(points)

    print("\n===== FINAL EXPLANATION =====")
    print(answer)


if __name__ == "__main__":
    main()
```

## Execution Commands (Windows)

Run each command from the folder containing the corresponding Python file:

```powershell
python exercise1.py
python exercise2.py
python exercise3.py
python exercise4.py
python exercise5.py
python exercise6.py
```
