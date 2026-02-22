"I developed a private RAG system that uses Vector Embeddings to perform semantic search over local documents. By orchestrating Llama 3 via Ollama and using ChromaDB for vector storage, I created a pipeline that allows for high-accuracy information retrieval without external API costs or data privacy risks.

Local RAG System with Llama 3
This project is a Retrieval-Augmented Generation (RAG) system that allows you to chat with your local documents (.txt files) privately using a local Large Language Model (LLM). It is built using LangChain Expression Language (LCEL) for a modern, modular pipeline.

🛠️ Tech Stack
LLM: Meta Llama 3 (via Ollama)

Embedding Model: all-MiniLM-L6-v2 (Hugging Face)

Vector Database: ChromaDB

Orchestration: LangChain

Environment: Python 3.13

📁 Project Structure
docs/: Place your text documents (e.g., Machine Learning notes) here.

ingest.py: Script to load, chunk, and embed your documents into the vector store.

chat.py: The retrieval-based chat interface using LCEL.

chroma_db/: Local folder where mathematical vectors are stored (ignored by Git).

🚀 Setup Instructions
1. Prerequisites
Install Ollama and pull the model:

PowerShell
ollama pull llama3
2. Environment Setup
Create and activate your virtual environment:

PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
Install dependencies:

PowerShell
pip install langchain-ollama langchain-chroma langchain-huggingface langchain_core
3. Usage
Ingest Data: Put your notes in /docs and run:

PowerShell
python ingest.py
Chat: Once the database is created, start the chat:

PowerShell
python chat.py
🧠 Core Concepts
Recursive Chunking: Text is split into 800-character segments with overlap to preserve context.

Semantic Search: Uses Cosine Similarity to find relevant data based on meaning rather than keywords.

Local Inference: Everything runs on your machine—no data is sent to external APIs.