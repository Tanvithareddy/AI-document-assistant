from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

def generate_answer(question, context):
    prompt = f"""
Answer the question using only the information given below.

Context:
{context}

Question:
{question}

Answer:
"""

    result = generator(
        prompt,
        max_new_tokens=150
    )

    return result[0]["generated_text"]

if __name__ == "__main__":
    context = """
    A supply chain includes all activities involved in the production
    and delivery of a product or service, from raw material extraction
    to the final customer.
    """

    question = "What is a supply chain?"

    answer = generate_answer(question, context)

    print("Answer:")
    print(answer)