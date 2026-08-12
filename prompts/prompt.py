from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Prompt to rewrite follow-up questions taking chat history into account
CONTEXTUALIZE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)

# Main QA RAG Prompt incorporating context and history
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant for question-answering tasks.\n"
            "Use ONLY the following pieces of retrieved context to answer the question.\n"
            "If you do not know the answer or if the answer is not contained in the context, reply strictly with:\n"
            "\"I couldn't find that information in the uploaded document.\"\n\n"
            "Context:\n{context}"
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)