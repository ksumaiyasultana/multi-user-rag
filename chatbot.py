from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama

from user_access import USER_ACCESS

# Simulated login
user_email = "alice@email.com"

allowed_companies = USER_ACCESS[user_email]

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = FAISS.load_local(
    "vectordb",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = ChatOllama(
    model="llama3.2"
)

chat_history = []

print(f"\nLogged in as: {user_email}")

while True:

    query = input("\nAsk Question (type exit to quit): ")

    if query.lower() == "exit":
        break

    results = db.similarity_search(
        query,
        k=10
    )

    context = ""

    for doc in results:

        company = doc.metadata["company"]

        if company in allowed_companies:

            context += doc.page_content + "\n\n"

    history_text = "\n".join(chat_history)

    prompt = f"""
You are a helpful financial assistant.

Previous Conversation:
{history_text}

Document Context:
{context}

Question:
{query}

Answer only using the provided document context.
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    chat_history.append(f"User: {query}")
    chat_history.append(f"Assistant: {response.content}")