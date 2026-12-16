import hashlib
import json
import math
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

ANSWER_MODEL = "qwen3.8-flash"
JUDGE_MODEL = "qwen4-max"
capture_setting = os.getenv("LANGFUSE_CAPTURE_QUERY_AND_RESPONSE", "false")
if capture_setting.strip().lower() not in {
    "1",
    "true",
    "yes",
    "0",
    "false",        
    "no",
}:
    raise ValueError(
        "LANGFUSE_CAPTURE_QUERY_AND_RESPONSE must be true or false."
    )
LANGFUSE_CAPTURE_QUERY_AND_RESPONSE = capture_setting.strip().lower() in {
    "1",
    "true",
    "yes",
}

langfuse = get_client()

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma(
    collection_name="medical_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"},
)


@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    alibaba_api_key = os.getenv("ALIBABA_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required to call the RAG models.")
    return OpenAI(
        api_key=alibaba_api_key,
        base_url="https://ws-l8wcqnu61g33xnkv.us-east-1.maas.aliyuncs.com/compatible-mode/v1",
    )


def llm(query: str, context: str) -> str:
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

    generation_input = (
        {"query": query, "context": context}
        if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE
        else {"context_characters": len(context)}
    )
    with langfuse.start_as_current_observation(
        as_type="generation",
        name="medical-answer",
        model=ANSWER_MODEL,
        model_parameters={"temperature": 0.5},
        input=generation_input,
    ) as generation:
        response = get_llm_client().chat.completions.create(
            model=ANSWER_MODEL,
            temperature=0.5,
            messages=messages,
        )

        answer = response.choices[0].message.content
        if answer is None:
            raise RuntimeError("The answer model returned an empty response.")

        usage_details = {}
        if response.usage is not None:
            if response.usage.prompt_tokens is not None:
                usage_details["input"] = response.usage.prompt_tokens
            if response.usage.completion_tokens is not None:
                usage_details["output"] = response.usage.completion_tokens
        generation.update(
            output=(
                {"answer": answer}
                if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE
                else {"answer_captured": False}
            ),
            usage_details=usage_details or None,
        )
    return answer



def generate_id(docs: list[Document]) -> list[str]:
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def read_pdf(file_name: str) -> list[Document]:
    docs = []

    pdf_reader = PdfReader(file_name)
    for i, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file_name, "page": i + 1},
                )
            )
    return docs


def index_pdf(file_name: str = "symptoms.pdf") -> int:
    docs = read_pdf(file_name)
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=10
    )
    chunks = text_splitter.split_documents(docs)
    vectorstore.add_documents(chunks, ids=generate_id(chunks))
    return len(chunks)


def retrieve_chunks(query: str, k: int = 2) -> list[tuple[Document, float]]:
    query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
    with langfuse.start_as_current_observation(
        as_type="retriever",
        name="medical-chroma-retrieval",
        input={"query": query} if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE else None,
        metadata={"query_sha256": query_hash, "top_k": k},
    ) as retrieval:
        results = vectorstore.similarity_search_with_score(query, k=k)
        retrieval.update(
            output=[
                {
                    "content": chunk.page_content,
                    "source": chunk.metadata.get("source"),
                    "page": chunk.metadata.get("page"),
                    "cosine_distance": float(distance),
                }
                for chunk, distance in results
            ]
        )
    return [(chunk, float(distance)) for chunk, distance in results]

def format_context(retrieved_chunks: list[tuple[Document, float]]) -> str:
    parts = []
    for index, (chunk, distance) in enumerate(retrieved_chunks, start=1):
        page = chunk.metadata.get("page", "?")
        parts.append(
            f"Source {index} | page {page} | cosine distance {distance:.3f}\n"
            f"{chunk.page_content}"
        )
    return "\n".join(parts)


def answer_question(
    query: str, k: int = 2
) -> tuple[str, list[tuple[Document, float]]]:
    trace_input = (
        {"question": query}
        if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE
        else {"question_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest()}
    )
    with langfuse.start_as_current_observation(
        as_type="chain",
        name="medical-rag-query",
        input=trace_input,
    ) as trace:
        retrieved_chunks = retrieve_chunks(query, k=k)
        answer = llm(query, format_context(retrieved_chunks))
        trace.update(
            output=(
                {"answer": answer}
                if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE
                else {"answer_captured": False}
            )
        )
    return answer, retrieved_chunks


def judge_response(
    question: str,
    answer: str,
    expected_answer: str,
    retrieved_contexts: list[str],
) -> dict[str, float | str]:
    contexts = retrieved_contexts
    judge_prompt = f"""
Evaluate a medical-reference RAG answer. Do not provide medical advice. Return one
JSON object with numeric scores from 0 to 1 and a brief explanation for each score:
- "faithfulness": Judge only whether each factual claim in the generated answer is
  supported by the retrieved context. Break the answer into atomic claims. Penalize
  unsupported details, contradictions, and citations that do not support the claim.
  Score the proportion and importance of claims supported; do not use the reference
  answer as evidence for faithfulness.
- "accuracy": Compare the generated answer with the question and reference answer.
  Give credit for medically equivalent paraphrases and correct supported details.
  Penalize factual errors, contradictions, and omissions of important reference facts.
  The reference is a target, not a required exact wording or exhaustive list. Do not
  reward details that conflict with the retrieved context.
- "faithfulness_reason": Identify the main supported and unsupported claims, citing
  short phrases from the retrieved context where possible.
- "accuracy_reason": Explain correctness and coverage against the reference, noting
  important omissions or errors.

Question: {question}
Reference answer: {expected_answer}
Retrieved context: {json.dumps(contexts, ensure_ascii=False)}
Generated answer: {answer}
"""
    judge_input = (
        {
            "question": question,
            "generated_answer": answer,
            "reference_answer": expected_answer,
            "retrieved_contexts": contexts,
        }
        if LANGFUSE_CAPTURE_QUERY_AND_RESPONSE
        else {
            "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
            "generated_answer_captured": False,
            "reference_answer_captured": False,
            "retrieved_context_count": len(contexts),
        }
    )
    with langfuse.start_as_current_observation(
        as_type="evaluator",
        name="rag-llm-judge",
            input=judge_input,
    ) as evaluator:
        response = get_llm_client().chat.completions.create(
            model=JUDGE_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict, evidence-based evaluation judge.",
                },
                {"role": "user", "content": judge_prompt},
            ],
        )
        raw_result = response.choices[0].message.content
        if raw_result is None:
            raise RuntimeError("The judge model returned an empty response.")

        result = json.loads(raw_result)
        for metric in ("faithfulness", "accuracy"):
            value = result.get(metric)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Judge returned an invalid {metric} score.")
        for reason in ("faithfulness_reason", "accuracy_reason"):
            if not isinstance(result.get(reason), str) or not result[reason].strip():
                raise ValueError(f"Judge response must include {reason}.")
        evaluator.update(output=result)
    return result


def main():
    try:
        index_pdf()

        while True:
            user_input = input(
                'Ask something (type "q" to terminate): '
            ).strip()

            if user_input.casefold() == "q":
                print("Good Luck")
                break

            response, _ = answer_question(user_input)
            print(f"Response:\n{response}\n\n")
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()