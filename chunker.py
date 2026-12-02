from document_processor import extract_text_from_pdf

def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks

if __name__ == "__main__":
    text = extract_text_from_pdf("sample.pdf")
    chunks = split_text(text)

    print("Total chunks:", len(chunks))
    print("\nFirst chunk:\n")
    print(chunks[0])