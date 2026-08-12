import streamlit as st

from services.vector_db import VectorDB
from services.rag import RAGService
from services.memory import MemoryService

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="PDF RAG Chatbot (Level 3)",
    page_icon="📄",
    layout="wide"
)

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------

with st.sidebar:

    st.title("📄 Advanced RAG Chatbot")
    st.caption("Level 3 Architecture")

    st.markdown("---")

    st.markdown("### ⚙️ Pipeline Features")
    st.markdown("- 🧠 **Conversational Memory**: Enabled")
    st.markdown("- 🔀 **Hybrid Retrieval**: BM25 + Vector Search (Top 10)")
    st.markdown("- 🎯 **Reranking**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2` -> Top 3)")

    st.markdown("---")

    if st.button("🗑️ Clear Chat & Memory"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.success("Vector Database & Hybrid Retriever Loaded")

# ---------------------------------------------------
# Session State Initialization
# ---------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------
# Load RAG Chain
# ---------------------------------------------------

@st.cache_resource
def load_chain():
    db = VectorDB.load()
    chain = RAGService.create_chain(db)
    return chain

try:
    chain = load_chain()
except Exception as e:
    st.error(f"Failed to load RAG Chain: {e}")
    st.stop()

# ---------------------------------------------------
# Title
# ---------------------------------------------------

st.title("📄 PDF Question Answering with Memory & Reranking")
st.caption("Ask questions about your PDF document with multi-turn conversational context.")

# ---------------------------------------------------
# Display Chat History
# ---------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------
# User Input & Interaction
# ---------------------------------------------------

question = st.chat_input("Ask a question about your PDF...")

if question:

    # 1. Show User Question in UI
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # 2. Format Chat History for Conversational Memory (excluding current user query)
    formatted_history = MemoryService.format_chat_history(st.session_state.messages[:-1])

    # 3. Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Searching document with Hybrid Retrieval & Reranker..."):
            try:
                response = chain.invoke(
                    {
                        "input": question,
                        "chat_history": formatted_history
                    }
                )

                answer = response.get("answer", "No answer generated.")
                context_docs = response.get("context", [])

                # Display Answer
                st.markdown(answer)

                # Display Reranked Context (Top 3 Chunks)
                if context_docs:
                    with st.expander("🔍 View Retrieved & Reranked Context Chunks (Top 3)"):
                        for idx, doc in enumerate(context_docs, 1):
                            score = doc.metadata.get("rerank_score", "N/A")
                            score_fmt = f"{score:.4f}" if isinstance(score, float) else str(score)
                            st.markdown(f"**Chunk {idx}** (Rerank Score: `{score_fmt}`):")
                            st.info(doc.page_content)

                # Append Assistant Response to Chat History
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:
                st.error(f"Error executing RAG chain: {e}")
                print(f"Error: {e}")