import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def run_injection():
    # 1. LOAD: Reading the files from your 'docs' folder
    print("--- 1. Loading Documents ---")
    loader = DirectoryLoader("./docs", glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()
    
    # 2. CHUNK: Breaking text into manageable pieces
    print("--- 2. Chunking Text ---")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    # 3. EMBED: Converting text to math (Free & Local)
    print("--- 3. Initializing Local Embedding Model (Downloading first time...) ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. STORE: Saving everything to a local database
    print("--- 4. Creating ChromaDB ---")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("--- SUCCESS! Database created in 'chroma_db' folder ---")

if __name__ == "__main__":
    run_injection()