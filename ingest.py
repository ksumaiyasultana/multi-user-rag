import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaEmbeddings


all_docs = []

pdf_folder = "data"

for pdf_file in os.listdir(pdf_folder):

    if pdf_file.endswith(".pdf"):

        loader = PyPDFLoader(
            os.path.join(pdf_folder, pdf_file)
        )

        docs = loader.load()

        company = pdf_file.replace(".pdf", "")

        for doc in docs:
            doc.metadata["company"] = company

        all_docs.extend(docs)


print(f"Total Pages Loaded: {len(all_docs)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(all_docs)

print(f"Total Chunks: {len(chunks)}")


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


vector_db = FAISS.from_documents(
    chunks,
    embeddings
)

vector_db.save_local("vectordb")

print("Vector Database Created Successfully")