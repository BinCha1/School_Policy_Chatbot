import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.storage._lc_store import create_kv_docstore
from langchain_groq import ChatGroq  # using Groq LLM

def get_rag_chain(documents):
    # ✅ Load the .env file
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")

    # Embedding model
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Vectorstore for child chunks
    vectorstore = Chroma(embedding_function=embedding_model)

    # Storage for parent docs
    store = InMemoryStore()
    docstore = create_kv_docstore(store)

    # Text splitter for child chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

    # Parent retriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=text_splitter,
    )

    retriever.add_documents(documents)

    # ✅ Groq LLM setup
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="mixtral-8x7b-v2"  # or llama3-70b-8192 etc.
    )

    return retriever, llm
