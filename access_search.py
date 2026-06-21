from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from user_access import USER_ACCESS


user_email = "alice@email.com"

query = "What was the revenue?"


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = FAISS.load_local(
    "vectordb",
    embeddings,
    allow_dangerous_deserialization=True
)

results = db.similarity_search(
    query,
    k=10
)

allowed_companies = USER_ACCESS[user_email]

print(f"\nUser: {user_email}")
print(f"Allowed Companies: {allowed_companies}")

print("\nResults\n")


for doc in results:

    company = doc.metadata["company"]

    if company in allowed_companies:

        print("=" * 50)

        print(company)

        print(doc.page_content)