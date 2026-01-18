from langchain_ollama import OllamaLLM


def generate_questions(text, n):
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
and the number 
\n\n
{n}

Consider the text as the context and generate exactly {n} questions based on this context which have a single answer.
The questions should cover important meanings of the text and be clear with proper sentence formation.
Please ensure you generate only {n} unique questions without repetition.
Output only the questions in the form of "Question: "
"""

    output = ollama.invoke(prompt)
    return output
