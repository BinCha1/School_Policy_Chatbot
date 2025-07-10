import os
import streamlit as st
from dotenv import load_dotenv
from policy_loader import load_school_policies
from rag_pipeline import get_rag_chain
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain.schema import format_document

# Load environment variables
load_dotenv()

#  Streamlit page setup
st.set_page_config(page_title="School Policy Chatbot", page_icon="📚")
st.title("📚 School Policy RAG Chatbot")

#  Initialize retriever and LLM
@st.cache_resource
def init():
    documents = load_school_policies("data/school_policies.json")
    retriever, llm = get_rag_chain(documents)
    return retriever, llm

retriever, llm = init()

#  Input for user query
query = st.text_input("Ask your question about school policies:")

#  Generate and display response
if query:
    relevant_docs = retriever.get_relevant_documents(query)

    # Format documents
    document_prompt = PromptTemplate(
        input_variables=["page_content", "title"],
        template="Title: {title}\nContent: {page_content}"
    )

    flattened_docs = [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "title": doc.metadata.get("title", "Untitled")}
        )
        for doc in relevant_docs
    ]

    context = "\n\n".join([
        format_document(doc, document_prompt) for doc in flattened_docs
    ])

    prompt = f"""You are a helpful assistant. Answer the question based only on the following context:

{context}

Question: {query}"""

    # 🔁 Call Gemini LLM
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        st.error(f"Error from LLM API: {e}")
        response = None

    # ✅ Output only the content
    st.markdown("### 🤖 Answer")
    if response:
        st.write(response.content if hasattr(response, "content") else str(response))
    else:
        st.write("Sorry, I couldn't get an answer.")

   
