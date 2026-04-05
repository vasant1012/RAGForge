from langchain.text_splitter import RecursiveCharacterTextSplitter
import fitz
import json


def chunk_documents(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_text(text)


def load_documents(file_path):
    if file_path.endswith(".pdf"):
        return load_pdf(file_path)
    elif file_path.endswith(".txt"):
        with open(file_path, "r") as f:
            return f.read()
    else:
        raise ValueError("Unsupported file format")


def load_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""

    for page_num, page in enumerate(doc):
        page_text = page.get_text()
        text += f"\n\n[Page {page_num + 1}]\n{page_text}"

    return text


def save_chunks(chunks, path="data/chunks.json"):
    with open(path, "w") as f:
        json.dump(chunks, f)


def load_chunks(path="data/chunks.json"):
    with open(path, "r") as f:
        return json.load(f)
