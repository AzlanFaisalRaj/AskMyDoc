from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings()

vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

retriever = vector_store.as_retriever(
    search_type="mmr",  
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)

model = ChatGroq(model="openai/gpt-oss-20b")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("RAG system initialized. You can now ask questions based on the document.")

print("Type '0' to quit the program.")

while True:
    query = input("Enter your question: ")
    if query == "0":
        print("Exiting the program.")
        break

    docs = retreiver.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke(context=context, question=query)

    response = model.invoke(final_prompt)

    print("\nAnswer:", response.content )



