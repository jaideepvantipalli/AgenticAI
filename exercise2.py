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
