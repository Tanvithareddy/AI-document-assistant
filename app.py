import streamlit as st
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄"
)

st.title("📄 AI Document Assistant")
st.write("Upload a PDF and ask questions about its content.")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_generator():
    generator = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct"
    )
    generator.generation_config.max_length = None
    generator.generation_config.max_new_tokens = 100
    generator.generation_config.do_sample = False
    generator.generation_config.temperature = None
    return generator

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    if not text.strip():
        st.error("Could not extract text from this PDF.")
        st.stop()

    chunk_size = 500
    overlap = 50

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    st.success(
        f"PDF loaded successfully! Total chunks: {len(chunks)}"
    )

    with st.spinner("Creating document embeddings..."):

        embedding_model = load_embedding_model()

        embeddings = embedding_model.encode(chunks)

        embeddings = np.array(embeddings).astype("float32")

        index = faiss.IndexFlatL2(
            embeddings.shape[1]
        )

        index.add(embeddings)

    question = st.text_input(
        "Ask a question about the PDF:"
    )

    if question:

        with st.spinner("Searching the document..."):

            question_embedding = embedding_model.encode(
                [question]
            )

            question_embedding = np.array(
                question_embedding
            ).astype("float32")

            distances, indices = index.search(
                question_embedding,
                3
            )

            context = ""

            for i in indices[0]:
                context += chunks[i] + "\n\n"

        with st.spinner("Generating answer..."):

            generator = load_generator()

            messages = [
                {
                    "role": "system",
                    "content": (
                        "Answer the question using only the "
                        "provided document information. "
                        "Give a short and clear answer. "
                        "If the answer is not available in "
                        "the document, say that it is not "
                        "available in the document."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Document information:\n\n"
                        f"{context}\n\n"
                        f"Question: {question}"
                    )
                }
            ]

            result = generator(
                messages
            )

            generated = result[0]["generated_text"]

            if isinstance(generated, list):
                answer = generated[-1]["content"]
            else:
                answer = generated

            st.subheader("Answer")
            st.write(answer)

        with st.expander("View retrieved document information"):

            for number, i in enumerate(indices[0], 1):

                st.write(
                    f"### Retrieved Section {number}"
                )

                st.write(chunks[i])