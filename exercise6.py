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
