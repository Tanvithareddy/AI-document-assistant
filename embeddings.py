from sentence_transformers import SentenceTransformer
from chunker import split_text
from document_processor import extract_text_from_pdf

text = extract_text_from_pdf("sample.pdf")
chunks = split_text(text)

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0][:10])