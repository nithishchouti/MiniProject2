from langchain_ollama import OllamaLLM

ollama = OllamaLLM(
    base_url='http://localhost:11434',
    model="llama3.1"
)


def generate_sa_questions(text, n):
    prompt = f"""
Given is the below text:
\n\n
{text}
\n\n
and the number 
\n\n
{n}

Consider the text as the context and generate exactly {n} short answer questions based on this context.
The questions should cover important meanings of the text and be clear with proper sentence formation.
Please ensure you generate only {n} unique questions without repetition.
Output only the questions in the form of "Question: "
"""

    output = ollama.invoke(prompt)
    return output

def generate_sa_response(ques, text):
    prompt = f"""
Given is the below text:
\n\n
{text}
\n\n
and a question
{ques}

Using only the information from the context, provide a clear answer to the short answer question.
Include only essential details for a complete response.
Answer should only be in the form of "Answer: "
"""

    output = ollama.invoke(prompt)
    return output
