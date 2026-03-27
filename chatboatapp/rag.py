import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from django.conf import settings

OPENAI_API_KEYS = settings.OPEN_API_KEY
embedding_model = OpenAIEmbeddings(openai_api_key=os.getenv("OPEN_API_KEY"))
chat_model = ChatOpenAI(api_key=os.getenv("OPEN_API_KEY"))

system_prompt = """
You are an assistant that answers questions based on the provided context.
Always answer in the same language as the question.
If you don't know, say 'I don't know'.
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

def vectorestore_from_chunks(chunks):
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    return FAISS.from_texts(
        texts = texts,
        embedding = embedding_model,
        metadatas = metadatas
    )
    
def get_ragchain(vectorstore):
    retriever = vectorstore.get_retriever(search_kwargs ={'k':4})
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    rag_chain = (
        {"context":retriever | format_docs, "questions":RunnablePassthrough()}
        | qa_prompt
        | chat_model
        | StrOutputParser()
    )
    return rag_chain

def ask_question_rag(questions,vectorstore):
    rag_chain = get_ragchain(vectorstore)
    return rag_chain.invoke(questions)