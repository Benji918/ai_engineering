from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()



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
    print(f"Second chunk content: {chunks[1].page_content[:]}...")  # Print first 200 characters of the second chunk


if __name__ == "__main__":
    main()