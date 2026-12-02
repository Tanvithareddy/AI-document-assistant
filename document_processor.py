from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text

if __name__ == "__main__":
    text = extract_text_from_pdf("sample.pdf")

    print("Characters extracted:", len(text))
    print("\nFirst 1000 characters:\n")
    print(text[:1000])