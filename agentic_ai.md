# Python Generative AI Lab

This repository contains Python lab exercises covering LLM-based agents, multi-agent workflows, LangGraph, and Retrieval-Augmented Generation (RAG) using Groq and LangChain.

## 1. Lab Folder Structure

```text
Python-GenAI-Lab/
│
├── .venv/                         # Virtual environment (created locally)
├── .env                           # Groq API key (do not upload to GitHub)
├── .gitignore                     # Files excluded from Git
├── requirements.txt               # Python dependencies
├── README.md                      # Lab setup and execution guide
│
├── exercise1.py                   # Campus intent classification agent
├── exercise2.py                   # Math, Python and grammar tool-routing agent
├── exercise3.py                   # Basic RAG using one text document
├── exercise4.py                   # LangGraph code generation and correction workflow
├── exercise5.py                   # Campus RAG using multiple text documents
└── exercise6.py                   # Research and Refiner multi-agent workflow
│
└── RAG/
    └── documents/
        ├── syllabus.txt            # Used by Exercise 3
        ├── handbook.txt            # Example campus document for Exercise 5
        ├── exam_rules.txt          # Example campus document for Exercise 5
        └── department.txt          # Example campus document for Exercise 5
```

**Important:** Keep the folder and file names consistent with the paths used in the Python programs. Exercise 3 expects `RAG/documents/syllabus.txt`. Exercise 5 reads all `.txt` files inside `RAG/documents/`.

## 2. Requirements

- Windows 10 or Windows 11
- Python 3.10 or later
- VS Code or another Python IDE
- Internet connection
- Groq API key

## 3. Create and Activate a Virtual Environment

Open Command Prompt or the VS Code terminal in the project root folder.

```powershell
python --version
python -m venv .venv
.venv\Scripts\activate
```

After activation, the terminal should show `(.venv)` before the current directory.

## 4. Install Dependencies

Upgrade pip (optional, but recommended):

```powershell
python -m pip install --upgrade pip
```

Install all project dependencies:

```powershell
pip install -r requirements.txt
```

If you maintain the dependency file manually, ensure it includes every package imported by the exercises. A suitable `requirements.txt` is:

```text
python-dotenv
openai
langchain
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-groq
langchain-chroma
langgraph
faiss-cpu
sentence-transformers
```

Install from this list with:

```powershell
pip install -r requirements.txt
```

## 5. Configure the Groq API Key

Create a file named `.env` in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your own Groq API key. Do not share the key or commit the `.env` file to GitHub.

Create a `.gitignore` file in the project root:

```gitignore
.venv/
.env
__pycache__/
*.pyc
```

## 6. Prepare RAG Documents

Create the folder `RAG/documents/` if it does not exist.

- For Exercise 3, add a text file named `syllabus.txt`.
- For Exercise 5, add one or more `.txt` files, such as `handbook.txt`, `exam_rules.txt`, and `department.txt`.
- Use UTF-8 text encoding.

Example:

```text
RAG/
└── documents/
    ├── syllabus.txt
    ├── handbook.txt
    ├── exam_rules.txt
    └── department.txt
```

## 7. Run the Lab Exercises

Run commands from the project root directory, with `.venv` activated.

| Exercise | Program | Description | Windows command |
|---|---|---|---|
| 1 | `exercise1.py` | Campus intent classification agent | `python exercise1.py` |
| 2 | `exercise2.py` | Tool-routing agent for math, Python and grammar | `python exercise2.py` |
| 3 | `exercise3.py` | Basic RAG using one text document and FAISS | `python exercise3.py` |
| 4 | `exercise4.py` | LangGraph code generation and correction workflow | `python exercise4.py` |
| 5 | `exercise5.py` | Campus RAG using multiple text documents and FAISS | `python exercise5.py` |
| 6 | `exercise6.py` | Research Agent followed by Refiner Agent | `python exercise6.py` |

To stop an interactive program, enter `exit` when prompted, or press `Ctrl+C`.

## 8. VS Code Interpreter Setup

1. Open the project folder in VS Code.
2. Press `Ctrl+Shift+P`.
3. Select **Python: Select Interpreter**.
4. Choose the interpreter inside `.venv`.
5. Open a new terminal and activate the environment if it is not activated automatically:

```powershell
.venv\Scripts\activate
```

## 9. Common Windows Commands

| Task | Command |
|---|---|
| Check Python version | `python --version` |
| Create virtual environment | `python -m venv .venv` |
| Activate environment | `.venv\Scripts\activate` |
| Deactivate environment | `deactivate` |
| Install dependencies | `pip install -r requirements.txt` |
| Install one package | `pip install package-name` |
| List installed packages | `pip list` |
| Save installed packages | `pip freeze > requirements.txt` |
| Run a Python file | `python filename.py` |

## 10. Troubleshooting

- **`GROQ_API_KEY` not found:** Check that `.env` is in the project root and the variable is named exactly `GROQ_API_KEY`.
- **`ModuleNotFoundError`:** Activate `.venv`, then run `pip install -r requirements.txt`.
- **Document not found:** Run the program from the project root and verify the `RAG/documents/` path and filename.
- **FAISS or embedding setup errors:** Confirm that `faiss-cpu` and `sentence-transformers` are installed in the active virtual environment.
- **Wrong Python interpreter:** Select the `.venv` interpreter in VS Code and reopen the terminal.

## Notes

- Exercises 1, 2 and 6 use the OpenAI Python SDK with Groq's OpenAI-compatible endpoint.
- Exercises 3 and 5 use LangChain, Groq, Hugging Face embeddings and FAISS for retrieval.
- Exercise 4 uses LangGraph and the Groq chat model.
- The FAISS vector store in these exercises is created in memory when the program runs; it is rebuilt on the next run.
- Never commit API keys, `.env` files or the `.venv` directory to version control.
