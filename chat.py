import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def start_chat():
    print("--- Initializing Chat System (Modern LCEL) ---")
    
    # 1. Math Model: Must match ingest.py
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    if not os.path.exists("./chroma_db"):
        print("Error: chroma_db folder not found. Run ingest.py first!")
        return

    # 2. Load Database & Retriever
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # 3. Local LLM: Connect to your running Ollama
    llm = OllamaLLM(model="llama3")

    # 4. Define the logic template
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # 5. The Chain: This replaces the broken 'create_retrieval_chain'
    # The '|' (pipe) sends data from one step to the next
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("--- Ready! Type 'exit' to stop ---")

    while True:
        user_input = input("\nAsk about Machine Learning: ")
        if user_input.lower() == 'exit':
            break
        
        print("Searching and generating...")
        try:
            response = rag_chain.invoke(user_input)
            print("\n--- AI RESPONSE ---")
            print(response)
        except Exception as e:
            print(f"Error: {e}")
        print("-" * 20)

if __name__ == "__main__":
    start_chat()