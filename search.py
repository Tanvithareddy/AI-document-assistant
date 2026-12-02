import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from chunker import split_text
from document_processor import extract_text_from_pdf

text = extract_text_from_pdf("sample.pdf")
chunks = split_text(text)

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)
embeddings = np.array(embeddings).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

question = input("Ask a question: ")

question_embedding = model.encode([question])
question_embedding = np.array(question_embedding).astype("float32")

distances, indices = index.search(question_embedding, 3)

print("\nRelevant information:\n")

for i in indices[0]:
    print(chunks[i])
    print("\n" + "-" * 60 + "\n")