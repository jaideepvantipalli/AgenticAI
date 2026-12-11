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
