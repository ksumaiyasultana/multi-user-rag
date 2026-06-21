import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama

from user_access import USER_ACCESS

st.set_page_config(page_title="Multi User Document Search")

st.title("📄 Multi User Document Search & Q&A")

email = st.selectbox(
    "Select User",
    list(USER_ACCESS.keys())
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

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

query = st.text_input("Ask a question")

if st.button("Submit"):

    allowed_companies = USER_ACCESS[email]

    results = db.similarity_search(
        query,
        k=10
    )

    context = ""

    for doc in results:

        company = doc.metadata["company"]

        if company in allowed_companies:

            context += doc.page_content + "\n\n"

    history_text = "\n".join(
        st.session_state.chat_history
    )

    prompt = f"""
You are a helpful financial assistant.

Previous Conversation:
{history_text}

Document Context:
{context}

Question:
{query}

Answer only using the provided context.
"""

    response = llm.invoke(prompt)

    answer = response.content

    st.session_state.chat_history.append(
        f"User: {query}"
    )

    st.session_state.chat_history.append(
        f"Assistant: {answer}"
    )

    st.write("### Answer")
    st.write(answer)

st.write("### Chat History")

for msg in st.session_state.chat_history:
    st.write(msg)