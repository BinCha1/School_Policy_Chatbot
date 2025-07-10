import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.storage._lc_store import create_kv_docstore
from langchain_google_genai import ChatGoogleGenerativeAI  

def get_rag_chain(documents):
    load_dotenv()
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY not found. Please set it in your .env file.")
    print("GOOGLE_API_KEY loaded successfully.")  # Debug print

    # Embeddings
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(embedding_function=embedding_model)

    #  Parent-child document storage
    store = InMemoryStore()
    docstore = create_kv_docstore(store)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

    #  Retriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=text_splitter,
    )
    retriever.add_documents(documents)

    #  Use Gemini 1.5 Flash from Google
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=google_api_key,
        temperature=0.3
    )

    return retriever, llm
