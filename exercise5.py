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
