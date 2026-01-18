from llama_questions import generate_questions
from llama_answers import generate_response
from dist_mmr import get_ranked_distractors_mmr
from sense2vec import Sense2Vec
import re

s2v = Sense2Vec().from_disk('s2v_old')


# Extract questions from the generated text
def extract_questions(generated_text):
    # Regular expression to find all lines starting with "Question:"
    questions = re.findall(r"Question: (.+)", generated_text)
    return questions


# Function to generate distractors for multiple-answer type questions
def generate_distractors_for_multiple_answers(answer, context):
    # Split the answer into individual items
    # answer_items = [item.strip() for item in answer.split(",")]
    answer_items = re.split(r',\s*(?!\d{1,3}(,\d{3})*\b)', answer)

    # Strip whitespace from each item and filter out any None values
    answer_items = [item.strip() for item in answer_items if item is not None]

    # Generate distractors for each item in the answer list
    all_distractors = []
    for item in answer_items:
        distractors = get_ranked_distractors_mmr(item, context, s2v, top_n=3, diversity=0.8)

        # Ensure distractors are unique and not too close to original items
        filtered_distractors = [d for d in distractors if d.lower() != item.lower()]
        all_distractors.append(filtered_distractors)

    # Combine distractors into alternative lists similar to the original answer format
    combined_distractors = []
    for i in range(len(all_distractors[0])):  # Assumes distractors are generated for all items
        combined = [all_distractors[j][i] if i < len(all_distractors[j]) else all_distractors[j][0] for j in
                    range(len(answer_items))]
        combined_distractors.append(", ".join(combined))

    return combined_distractors
