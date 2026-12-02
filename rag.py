import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from chunker import split_text
from document_processor import extract_text_from_pdf

text = extract_text_from_pdf("sample.pdf")
chunks = split_text(text)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embedding_model.encode(chunks)
embeddings = np.array(embeddings).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)
generator.generation_config.max_length = None
generator.generation_config.max_new_tokens = 100
generator.generation_config.do_sample = False
generator.generation_config.temperature = None

def ask_question(question):
    question_embedding = embedding_model.encode([question])
    question_embedding = np.array(question_embedding).astype("float32")

    distances, indices = index.search(question_embedding, 3)

    context = ""

    for i in indices[0]:
        context += chunks[i] + "\n"

    prompt = f"""Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:"""

    result = generator(
        prompt,
        return_full_text=False,
        clean_up_tokenization_spaces=False
    )

    answer = result[0]["generated_text"]

    if "Answer:" in answer:
        answer = answer.split("Answer:", 1)[1].strip()

    return answer


if __name__ == "__main__":
    question = input("Question: ")

    answer = ask_question(question)

    print("\nAnswer:")
    print(answer)