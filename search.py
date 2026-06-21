from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = FAISS.load_local(
    "vectordb",
    embeddings,
    allow_dangerous_deserialization=True
)

query = "What was the revenue?"

results = db.similarity_search(
    query,
    k=3
)

for i, doc in enumerate(results):

    print(f"\nResult {i+1}")
    print("-" * 50)

    print(doc.page_content)

    print("\nCompany:")
    print(doc.metadata.get("company"))