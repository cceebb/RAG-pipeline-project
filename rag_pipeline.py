import sys
!{sys.executable} -m pip install -q pypdf langchain-text-splitters langchain-community faiss-cpu sentence-transformers langchain-google-genai langchain langchain-classic

import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
os.environ["GOOGLE_API_KEY"] = ""

from google.colab import files

print("Please choose a PDF file to upload...")
uploaded = files.upload()
pdf_path = list(uploaded.keys())[0]
print(f"\nUploaded: {pdf_path}")

reader = PdfReader(pdf_path)
pdf_text = ""
for page in reader.pages:
    extracted = page.extract_text()
    if extracted:
        pdf_text += extracted + "\n"

print(f"Number of pages: {len(reader.pages)}")
print(f"Total characters extracted: {len(pdf_text)}")

if len(pdf_text.strip()) == 0:
    raise ValueError("No text could be extracted from this PDF. It might be a scanned/image-only PDF.")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
text_chunks = splitter.split_text(pdf_text)
print(f"Number of chunks created: {len(text_chunks)}")

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_db = FAISS.from_texts(text_chunks, embedding_model)
print("Vector database created successfully.")

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
instruction_template = """
You are a helpful assistant. Answer the user's question using ONLY the provided context from the document.
Be clear, specific, and definite in your answer — do not hedge unnecessarily.
If the answer is not present in the context, say "I don't know based on the document."

Document Context:
{context}

Question: {input}

Answer:"""

prompt_rule = ChatPromptTemplate.from_template(instruction_template)

document_handler = create_stuff_documents_chain(llm, prompt_rule)
rag_pipeline = create_retrieval_chain(
    vector_db.as_retriever(search_kwargs={"k": 4}),
    document_handler
)

print("\nPDF is ready! Ask your questions below (type 'exit' to stop).\n")

while True:
    user_question = input("Your question: ").strip()
    if user_question.lower() in ["exit", "quit"]:
        print("Session ended.")
        break
    response = rag_pipeline.invoke({"input": user_question})
    print("\nAI Generated Answer:")
    print(response["answer"])
    print("-" * 60)
