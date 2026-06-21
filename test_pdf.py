from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/company_a.pdf")

docs = loader.load()

print("Pages Loaded:", len(docs))

print("\n===== PDF CONTENT =====\n")

print(docs[0].page_content)