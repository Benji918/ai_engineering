import argparse
import csv
import json
import math
import os
from threading import Event
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

import instructor
from langfuse import Evaluation, get_client
from langfuse.openai import AsyncOpenAI
from openai import RateLimitError
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
)

from rag import (
    ANSWER_MODEL,
    JUDGE_MODEL,
    answer_question,
    index_pdf,
    judge_response,
    langfuse,
)

ROOT = Path(__file__).resolve().parent
DATASET_FILE = ROOT / "data" / "symptom_rag_eval.json"
RESULTS_DIR = ROOT / "results"
DATASET_NAME = "symptoms-pdf-rag-eval"
EXPERIMENT_NAME = "Symptoms PDF RAG quality"
RATE_LIMITED = Event()


def load_items() -> list[dict[str, Any]]:
    with DATASET_FILE.open(encoding="utf-8") as file:
        payload = json.load(file)

    items = payload.get("items")
    # if not isinstance(items, list) or len(items) != 50:
    #     raise ValueError(f"{DATASET_FILE} must contain exactly 50 items.")

    conditions = set()
    for item in items:
        question = item.get("input", {}).get("question")
        expected_answer = item.get("expected_output", {}).get("answer")
        metadata = item.get("metadata", {})
        condition = metadata.get("condition")
        page = metadata.get("page")
        if not all(
            (
                isinstance(question, str) and question.strip(),
                isinstance(expected_answer, str) and expected_answer.strip(),
                isinstance(condition, str) and condition.strip(),
                isinstance(page, int) and page > 0,
            )
        ):
            raise ValueError(f"Invalid dataset item: {item!r}")
        if condition in conditions:
            raise ValueError(f"Duplicate condition in dataset: {condition}")
        conditions.add(condition)
    return items


def require_credentials() -> None:
    required = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "GROQ_API_KEY")
    missing = [name for name in required if not os.getenv(name)]
    if not (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")):
        missing.append("LANGFUSE_BASE_URL (or LANGFUSE_HOST)")
    if missing:
        raise RuntimeError(
            "Set these environment variables in your shell or local .env before "
            f"using Langfuse: {', '.join(missing)}"
        )


def create_dataset(items: list[dict[str, Any]]) -> None:
    langfuse.create_dataset(
        name=DATASET_NAME,
        description=(
            "Fifty source-grounded questions covering 50 conditions in "
            "symptoms.pdf. Reference answers are evaluation targets, not clinical advice."
        ),
        metadata={"source": "symptoms.pdf", "item_count": len(items)},
        input_schema={
            "type": "object",
            "required": ["question"],
            "properties": {"question": {"type": "string"}},
        },
        expected_output_schema={
            "type": "object",
            "required": ["answer"],
            "properties": {"answer": {"type": "string"}},
        },
    )
    for index, item in enumerate(items, start=1):
        langfuse.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"symptoms-condition-{index:02d}",
            input=item["input"],
            expected_output=item["expected_output"],
            metadata=item["metadata"],
        )
    langfuse.flush()
    print(f"Created Langfuse dataset {DATASET_NAME!r} with {len(items)} items.")


def create_metrics() -> tuple[Any, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    alibaba_api_key = os.getenv("ALIBABA_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required to run the RAG experiment.")

    judge_client = AsyncOpenAI(
        # api_key=api_key,
        # base_url="https://api.groq.com/openai/v1",
        api_key=alibaba_api_key,
        base_url="https://ws-l8wcqnu61g33xnkv.us-east-1.maas.aliyuncs.com/compatible-mode/v1",
    )
    ragas_llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=judge_client,
        mode=instructor.Mode.MD_JSON,
        max_tokens=4096,
    )
    return (
        ContextRecall(llm=ragas_llm),
        ContextPrecision(llm=ragas_llm),
    )


def make_evaluator(metrics: tuple[Any, Any]):
    context_recall, context_precision = metrics

    async def evaluate(
        *,
        input: dict[str, str],
        output: dict[str, Any],
        expected_output: dict[str, str],
        **_: Any,
    ) -> list[Evaluation]:
        if RATE_LIMITED.is_set():
            raise RuntimeError("Experiment stopped after an earlier provider rate limit.")

        question = input["question"]
        response = output["answer"]
        contexts = output["retrieved_contexts"]
        reference = expected_output["answer"]
        try:
            judge_result = judge_response(
                question=question,
                answer=response,
                expected_answer=reference,
                retrieved_contexts=contexts,
            )
        except RateLimitError as error:
            RATE_LIMITED.set()
            raise RuntimeError(
                "LLM judging stopped because the judge provider rate-limited a request."
            ) from error

        evaluations = [
            Evaluation(
                name="faithfulness",
                value=float(judge_result["faithfulness"]),
                comment=str(judge_result["faithfulness_reason"]),
                metadata={"judge_model": JUDGE_MODEL},
            ),
            Evaluation(
                name="answer_correctness",
                value=float(judge_result["accuracy"]),
                comment=str(judge_result["accuracy_reason"]),
                metadata={"judge_model": JUDGE_MODEL},
            ),
        ]
        scorers = (
            (
                "context_recall",
                lambda: context_recall.ascore(
                    user_input=question,
                    retrieved_contexts=contexts,
                    reference=reference,
                ),
            ),
            (
                "context_precision",
                lambda: context_precision.ascore(
                    user_input=question,
                    reference=reference,
                    retrieved_contexts=contexts,
                ),
            ),
        )
        for name, scorer in scorers:
            try:
                result = await scorer()
            except RateLimitError as error:
                RATE_LIMITED.set()
                raise RuntimeError(
                    "RAGAS evaluation stopped because the judge provider "
                    "rate-limited a request."
                ) from error
            value = result.value
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Ragas returned an invalid {name} score: {value!r}")
            evaluations.append(
                Evaluation(
                    name=name,
                    value=float(value),
                    comment=result.reason,
                    metadata={"judge_model": JUDGE_MODEL},
                )
            )
        return evaluations

    return evaluate


def get_item_value(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item[key]
    return getattr(item, key)


def write_results(result: Any) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "rag_eval_scores.csv"
    chart_path = RESULTS_DIR / "rag_eval_scores.png"
    metric_names = (
        "faithfulness",
        "answer_correctness",
        "context_recall",
        "context_precision",
    )

    rows = []
    for item_result in result.item_results:
        item = item_result.item
        item_input = get_item_value(item, "input")
        metadata = get_item_value(item, "metadata") or {}
        scores = {
            evaluation.name: evaluation.value
            for evaluation in item_result.evaluations
        }
        rows.append(
            {
                "condition": metadata["condition"],
                "page": metadata["page"],
                "question": item_input["question"],
                "answer": item_result.output["answer"],
                "retrieved_pages": ", ".join(
                    str(page) for page in item_result.output["retrieved_pages"]
                ),
                **{name: scores.get(name) for name in metric_names},
            }
        )

    complete_rows = []
    for row in rows:
        if all(
            isinstance(row[metric], (int, float))
            and not isinstance(row[metric], bool)
            and math.isfinite(row[metric])
            and 0 <= row[metric] <= 1
            for metric in metric_names
        ):
            complete_rows.append(row)
    if not complete_rows:
        if RATE_LIMITED.is_set():
            raise RuntimeError(
                "Experiment stopped after a provider rate limit before any item "
                "received all metric scores."
            )
        raise RuntimeError("No experiment items have a complete set of metric scores.")
    if len(complete_rows) < 50:
        print(
            f"Only {len(complete_rows)} of 50 items have complete scores; "
            "the CSV and chart will show completed items only."
        )

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(complete_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means = {
        metric: sum(row[metric] for row in complete_rows) / len(complete_rows)
        for metric in metric_names
    }
    figure, (average_axis, item_axis) = plt.subplots(
        2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 2]}
    )
    average_axis.bar(
        ("Faithfulness", "Answer correctness", "Context recall", "Context precision"),
        [means[metric] for metric in metric_names],
        color=("#4472C4", "#70AD47", "#ED7D31", "#A5A5A5"),
    )
    average_axis.set_ylim(0, 1)
    average_axis.set_ylabel("Mean score")
    average_axis.set_title("Average RAG evaluation scores")
    average_axis.grid(axis="y", alpha=0.25)

    for metric in metric_names:
        item_axis.plot(
            range(1, len(complete_rows) + 1),
            [row[metric] for row in complete_rows],
            marker=".",
            linewidth=1,
            label=metric.replace("_", " ").title(),
        )
    item_axis.set_ylim(0, 1)
    item_axis.set_xlabel("Dataset question")
    item_axis.set_ylabel("Score")
    item_axis.set_title("RAG evaluation scores by question")
    item_axis.legend(ncol=2)
    item_axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(chart_path, dpi=160)
    plt.close(figure)
    return csv_path, chart_path


def run_experiment() -> None:
    print(f"RAG answer model: {ANSWER_MODEL}")
    print(f"RAGAS judge model: {JUDGE_MODEL}")
    dataset = langfuse.get_dataset(DATASET_NAME)
    index_pdf()
    metrics = create_metrics()

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        if RATE_LIMITED.is_set():
            raise RuntimeError("Experiment stopped after an earlier provider rate limit.")
        item_input = get_item_value(item, "input")
        question = item_input["question"]
        try:
            answer, retrieved = answer_question(question, k=2)
        except RateLimitError as error:
            RATE_LIMITED.set()
            raise RuntimeError(
                "RAG generation stopped because the answer provider "
                "rate-limited a request."
            ) from error
        return {
            "answer": answer,
            "retrieved_contexts": [chunk.page_content for chunk, _ in retrieved],
            "retrieved_pages": [
                chunk.metadata.get("page") for chunk, _ in retrieved
            ],
        }

    RATE_LIMITED.clear()
    result = dataset.run_experiment(
        name=EXPERIMENT_NAME,
        description=(
            "Ragas evaluation of faithfulness, reference-based answer correctness, "
            "and retrieval context quality for symptoms.pdf."
        ),
        task=task,
        evaluators=[make_evaluator(metrics)],
        max_concurrency=1,
    )
    csv_path, chart_path = write_results(result)
    if RATE_LIMITED.is_set():
        raise RuntimeError(
            "Experiment stopped after a provider rate limit. Partial results were "
            f"saved to {csv_path} and {chart_path}; rerun after the limit clears."
        )
    if len(result.item_results) != 50:
        raise RuntimeError(
            f"Experiment returned {len(result.item_results)} of 50 dataset items."
        )
    print(result.format())
    print(f"Scores CSV: {csv_path}")
    print(f"Chart: {chart_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the approved Langfuse dataset or run its RAG evaluation."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--create-dataset",
        action="store_true",
        help="Create the approved 50-item Langfuse dataset.",
    )
    action.add_argument(
        "--run",
        action="store_true",
        help="Run the experiment against the Langfuse dataset and save a chart.",
    )
    args = parser.parse_args()
    items = load_items()
    require_credentials()
    try:
        if args.create_dataset:
            create_dataset(items)
        else:
            run_experiment()
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
