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

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("Total vectors stored:", index.ntotal)
print("Vector dimension:", dimension)