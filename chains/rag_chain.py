from services.rag import RAGService


def get_rag_chain(vector_db):
    return RAGService.create_chain(vector_db)