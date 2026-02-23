# PDF Q&A RAG Bot 

A local RAG application that allows you to ask multiple questions across multiple PDFs. It uses **Llama2**, **LangChain**, **DocArray**, and **sentence-transformers** to create a semantic search + Q&A system that runs entirely local.

## Features 
- Loads all PDFs in a folder for unified Q&A session.
- Chunk PDFs for accurate retrieval and embeddings.
- Generate answers *grounded in the PDF content*.
- Fully local setup using Llama2 via Ollama.

## Project Structure 
```bash
rag_pdf_rag/
│
├── data/ # Folder containing your PDFs
│ └── *.pdf
│
├── rag_pdf_qa.py # Main Python script
├── requirements.txt # Python dependencies
└── README.md # Project documentation
```

## Setup
*This was created and tested in Python 3.10*

- Clone the repository
```bash
git clone ......
cd RAG_project
```
- Create a virtual environment 
```bash
python3.10 -m venv venv
source venv/bin/activate 
```
- Install dependencies 
```bash 
pip install --upgrade pip
pip install -r requirements.txt
```
- Install and setup Ollama + Llama2
- Install Ollama: https://ollama.com
```bash
ollama pull llama2 

ollama run llama2
```

## Add your PDFs
Place all your PDFs into the data/ folder
```bash
data/
├── course1.pdf
├── course2.pdf
└── notes.pdf
```
## Running the RAG Bot 
```bash 
python rag_pdf_qa.py
```