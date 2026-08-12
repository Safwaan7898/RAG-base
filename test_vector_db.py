from services.vector_db import VectorDB
from langchain.schema import Document

# Use a small in-memory document for tests instead of an external PDF file
docs = [Document(page_content="Test document content", metadata={"source": "test"})]

# Ensure the vector DB can be loaded (creation/persistence is handled elsewhere)
db = VectorDB.load()

print("Database Loaded Successfully")