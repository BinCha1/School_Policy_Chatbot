import json
from langchain.schema import Document

def load_school_policies(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for item in data:
        # Use .get() to safely access title and content
        title = item.get("title", "Untitled")
        content = item.get("content", "")

        metadata = {"title": title}
        documents.append(Document(page_content=content, metadata=metadata))

    return documents
