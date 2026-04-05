import requests
from src.config import OLLAMA_MODEL

OLLAMA_URL = "http://localhost:11434/api/generate"


def generate_answer(query, context):
    prompt = f"""
            You are a helpful assistant. Answer strictly based on
            the provided context.

            Context:
            {context}

            Question:
            {query}

            If the answer is not in the context, say "I don't know".
            """

    response = requests.post(
        OLLAMA_URL, json={"model": OLLAMA_MODEL,
                          "prompt": prompt, "stream": False}
    )

    result = response.json()
    return result["response"]
