from annotated_types import doc
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader
import os
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
load_dotenv()

client = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)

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


def llm(query, context):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY
    the provided source documents below.

      Rules you must follow:
      1. Base your answer ONLY on the provided sources — do not use outside knowledge
      2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
      this question."
      3. Cite sources using [Source N] notation whenever you use information from them and the page number too [Page N] if available. If the source doesn't have a page number, just use [Source N].
      4. If sources contradict each other, mention the contradiction
      5. Be concise — answer in 3-5 sentences unless the question requires more detail
      6. Never speculate or make assumptions beyond what the sources say

      Sources:
      {context}'''

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': query},
    ]

    response = client.chat.completions.create(
        model='openai/gpt-oss-20b',
        temperature=0.5,
        messages=messages
    )

    return response.choices[0].message.content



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
                         metadata={"source": file_name, "page": i + 1}))
    return docs




def main():
    docs = read_pdf("symptoms.pdf")
    # print(f"Number of documents read: {len(docs)}")

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=10
    )
    chunks = text_splitter.split_documents(docs)
    # print(f"Number of chunks created: {len(chunks)}")
    # print(f"First chunk content: {chunks[0].page_content[:]}...")  # Print first 200 characters of the first chunk
    # print(f"Second chunk content: {chunks[1].page_content[:]}...\n\n\n")  # Print first 200 characters of the second chunk

    id = generate_id(chunks)
    vectorstore.add_documents(chunks, ids=id)

   

    all_docs = vectorstore.get()
    # print(f"Number of documents in vectorstore: {len(all_docs['documents'])}")
    # print(f"First document in vectorstore: {all_docs['documents'][0]}")

    while True:
        user_input = input(
            'Ask something (type "q" to terminate): ').strip().lower()

        if user_input == 'q':
            print('Good Luck')
            break

        retrieved_chunks = vectorstore.similarity_search_with_score(user_input, k=2)

        parts = []

        for i, (chunk, score) in enumerate(retrieved_chunks):
            parts.append(
                f'Source {i+1} | page {chunk.metadata.get('page', '?')} | cosine similarity {score: .3f} \n {chunk.page_content}'
            )


        context = "\n".join(parts)
        # print(f"Context:\n{context}\n\n\n")


        llm_response = llm(user_input, context)
        print(f"Response:\n{llm_response}\n\n\n")







if __name__ == "__main__":
    main()