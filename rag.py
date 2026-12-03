from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader
import os
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True},
)

vectorstore = Chroma(
    collection_name='medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]

def read_pdf(file_name):
    docs = []

    pdf_reader = PdfReader(file_name)
    for i, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        if text:
            docs.append(
                Document(page_content=text, 
                         metadata={"source": file_name}, 
                         id=i))
    return docs




def main():
    docs = read_pdf("symptoms.pdf")
    # print(f"Number of documents read: {len(docs)}")

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=10
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Number of chunks created: {len(chunks)}")
    print(f"First chunk content: {chunks[0].page_content[:]}...")  # Print first 200 characters of the first chunk
    print(f"Second chunk content: {chunks[1].page_content[:]}...\n\n\n")  # Print first 200 characters of the second chunk

    id = generate_id(chunks)
    vectorstore.add_documents(chunks, ids=id)

   

    all_docs = vectorstore.get()
    print(f"Number of documents in vectorstore: {len(all_docs['documents'])}")
    print(f"First document in vectorstore: {all_docs['documents'][0]}")

if __name__ == "__main__":
    main()