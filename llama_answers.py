from langchain_ollama import OllamaLLM


def generate_response(ques, text):
    ollama = OllamaLLM(
        base_url='http://localhost:11434',
        model="llama3.1"
    )
    # Construct the prompt based on user input

    prompt = f"""
Given is the below text:
\n\n
{text}
\n\n
and a question
{ques}

Using only the information from the context, provide a clear, concise answer in a few words to the question.
Avoid repeating any part of the question in the answer, and include only essential details for a complete response.
Answer in the form of "Answer: "
"""

    output = ollama.invoke(prompt)
    return output
