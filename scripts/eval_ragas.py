"""Ragas 인라인 평가 — pgvector/FAISS/Qdrant 3개 트랙의 RAG 품질을 정량 비교한다.

각 트랙에 대해 고정된 질의 세트로 검색(vector_stores.search)과 답변 생성
(chat.completions.create)을 실제로 실행해 (question, retrieved_contexts, answer,
reference) 데이터셋을 만들고, Llama Stack의 eval API로 Ragas 인라인 provider
(trustyai_ragas_inline)에 넘겨 Faithfulness / Answer Relevancy / Context
Precision / Context Recall 4개 메트릭을 계산한다.

전제조건: `ingest.py`로 3개 트랙 모두 "support-docs-ko" vector store 적재가 끝나 있어야
하고, LlamaStackDistribution에 TRUSTYAI_EMBEDDING_MODEL env var가 설정돼
trustyai_ragas_inline provider가 등록돼 있어야 한다 (README 참고).
"""
from __future__ import annotations

import time

from tabulate import tabulate

from common import client_for, print_header

VECTOR_STORE_NAME = "support-docs-ko"
# llama-stack은 provider_id가 접두된 전체 id를 요구한다 (webapp/app.py의 MODEL_NAME과 동일).
MODEL_NAME = "vllm-inference/qwen2.5-7b"
RAGAS_PROVIDER_ID = "trustyai_ragas_inline"
SCORING_FUNCTIONS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

TRACKS = [
    ("① pgvector", "PGVECTOR_LLS_URL", "pgvector", "vector"),
    ("② FAISS", "FAISS_LLS_URL", "faiss", "vector"),
    ("③ Qdrant", "QDRANT_LLS_URL", "qdrant", "hybrid"),
]

# data/docs/ 10건 각각에 대응하는 평가 질문 + 기준 답변(reference). reference는 해당 문서
# 본문을 근거로 직접 작성했다 (ragas의 context_recall/answer_similarity가 이 값과 비교한다).
EVAL_QUESTIONS = [
    {
        "question": "배송 조회는 어떻게 하나요?",
        "reference": "마이페이지 > 주문내역(주문/배송조회)에서 실시간으로 확인할 수 있고, "
        "운송장 번호를 클릭하면 택배사 홈페이지로 연결되어 상세 위치를 추적할 수 있습니다.",
    },
    {
        "question": "배송비 환불 규정이 궁금해요",
        "reference": "회사 귀책(오배송·상품불량·파손)이면 왕복 배송비를 회사가 부담해 전액 "
        "환불하고, 단순 변심 반품이면 왕복 배송비를 고객이 부담해 환불 금액에서 차감합니다. "
        "처리는 상품 회수 확인 후 3영업일 이내입니다.",
    },
    {
        "question": "반품 신청은 어떻게 하나요?",
        "reference": "상품 수령일로부터 7일 이내에 마이페이지 > 주문내역에서 반품 신청을 하고, "
        "택배기사가 회수하거나 직접 발송하면 검수 완료 후 3영업일 이내 환불됩니다.",
    },
    {
        "question": "어떤 결제 수단을 쓸 수 있나요?",
        "reference": "신용카드/체크카드, 실시간 계좌이체, 무통장입금, 네이버페이·카카오페이·"
        "페이코 간편결제, 휴대폰 소액결제(최대 30만원), 적립금/쿠폰 복합결제를 지원합니다.",
    },
    {
        "question": "회원가입은 어떻게 하나요?",
        "reference": "홈페이지 우측 상단 회원가입 버튼을 눌러 이메일 또는 휴대폰 본인인증 후 "
        "아이디·비밀번호 등 필수 정보를 입력하고 약관에 동의하면 가입되며, 네이버·카카오·구글 "
        "소셜 간편가입도 가능합니다.",
    },
    {
        "question": "회원 탈퇴하면 쿠폰은 어떻게 되나요?",
        "reference": "탈퇴와 동시에 보유 적립금, 쿠폰, 등급 혜택이 모두 소멸되며 복구할 수 "
        "없습니다.",
    },
    {
        "question": "쿠폰은 어떻게 사용하나요?",
        "reference": "마이페이지 > 쿠폰함에서 보유 쿠폰을 확인하고 주문서 작성 화면의 쿠폰 적용 "
        "항목에서 선택해 즉시 할인받을 수 있으며, 한 번의 주문에 1개만 적용 가능합니다.",
    },
    {
        "question": "AS 신청은 어떻게 하나요?",
        "reference": "고객센터 > AS/수리 접수에서 모델명·구매일자·증상을 입력하고 택배 수거 또는 "
        "서비스센터 방문 중 선택하며, 제조일로부터 1년 이내 정상 사용 중 발생한 고장은 무상 "
        "수리 대상입니다.",
    },
    {
        "question": "비밀번호를 재설정하려면 어떻게 하나요?",
        "reference": "로그인 화면에서 비밀번호 찾기를 클릭해 이메일 또는 휴대폰 인증 후 새 "
        "비밀번호를 설정하면 즉시 적용되고, 기존에 로그인돼 있던 다른 기기는 자동으로 "
        "로그아웃됩니다.",
    },
    {
        "question": "주문 취소는 언제까지 가능한가요?",
        "reference": "결제완료 또는 상품준비중 상태일 때만 취소가 가능하고, 배송중이거나 "
        "배송완료 상태에서는 취소가 불가능해 반품 절차를 이용해야 합니다.",
    },
]


def vector_store_id_for(client) -> str:
    for vs in client.vector_stores.list():
        if vs.name == VECTOR_STORE_NAME:
            return vs.id
    raise RuntimeError(
        f"'{VECTOR_STORE_NAME}' vector store를 찾을 수 없습니다. 먼저 ingest.py를 실행하세요."
    )


def retrieved_contexts_for(client, vs_id: str, query: str, search_mode: str) -> list[str]:
    results = client.vector_stores.search(vector_store_id=vs_id, query=query, search_mode=search_mode)
    contexts = []
    for item in results.data[:3]:
        text = "".join(getattr(c, "text", "") for c in getattr(item, "content", []) or [])
        contexts.append(text.strip())
    return contexts


def generate_answer(client, query: str, contexts: list[str]) -> str:
    context_block = "\n\n".join(contexts)
    prompt = (
        "다음은 고객지원 문서에서 검색된 내용입니다.\n\n"
        f"{context_block}\n\n"
        "위 내용만 근거로 삼아 아래 질문에 한국어로 간결하게 답변하세요. "
        "문서에 없는 내용은 모른다고 답하세요.\n\n"
        f"질문: {query}"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def build_dataset_rows(client, vs_id: str, search_mode: str) -> list[dict]:
    rows = []
    for item in EVAL_QUESTIONS:
        contexts = retrieved_contexts_for(client, vs_id, item["question"], search_mode)
        answer = generate_answer(client, item["question"], contexts)
        rows.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": contexts,
                "response": answer,
                "reference": item["reference"],
            }
        )
    return rows


def _register_dataset(client, dataset_id: str, rows: list[dict]) -> None:
    try:
        client.beta.datasets.unregister(dataset_id)
    except Exception:  # noqa: BLE001 - 처음 실행이면 없는 게 정상
        pass
    client.beta.datasets.register(
        dataset_id=dataset_id, purpose="eval/question-answer", source={"type": "rows", "rows": rows}
    )


def _run_eval_job(client, dataset_id: str, benchmark_id: str, metric: str):
    """벤치마크를 등록하고 eval job을 실행해 끝까지 기다린 뒤 (성공 여부, 점수)를 반환한다."""
    try:
        client.alpha.benchmarks.unregister(benchmark_id)
    except Exception:  # noqa: BLE001 - 처음 실행이면 없는 게 정상
        pass
    client.alpha.benchmarks.register(
        benchmark_id=benchmark_id,
        dataset_id=dataset_id,
        scoring_functions=[metric],
        provider_id=RAGAS_PROVIDER_ID,
    )
    job = client.alpha.eval.run_eval(
        benchmark_id=benchmark_id,
        benchmark_config={
            "eval_candidate": {
                "type": "model",
                "model": MODEL_NAME,
                "sampling_params": {"strategy": {"type": "greedy"}, "max_tokens": 300},
            }
        },
    )

    deadline = time.time() + 300
    status = "in_progress"
    while time.time() < deadline:
        job_status = client.alpha.eval.jobs.status(job.job_id, benchmark_id=benchmark_id)
        status = job_status.status
        if status in ("completed", "failed"):
            break
        time.sleep(5)

    if status != "completed":
        return False, None

    result = client.alpha.eval.jobs.retrieve(job.job_id, benchmark_id=benchmark_id)
    scoring_result = result.scores.get(metric)
    if scoring_result is None:
        return False, None
    score = scoring_result.aggregated_results.get(metric)
    # NaN(계산 자체는 됐지만 유효하지 않은 값, 예: 빈 응답)은 JSON 직렬화 과정에서 null(=None)이
    # 되어 넘어온다 — 에러는 아니었지만 실제로는 실패와 동일하게 취급해야 sum()에서 죽지 않는다.
    if score is None:
        return False, None
    return True, score


def run_one_metric(client, dataset_id: str, rows: list[dict], track_id: str, metric: str) -> float | None:
    """메트릭 하나를 담은 벤치마크를 실행한다. 트랙당 4번(메트릭별) 따로 실행해, 한 메트릭의
    실패가 나머지 메트릭 결과까지 잃게 만들지 않도록 한다.

    참고: Ragas 0.3.0의 LLM-as-judge 기반 메트릭(faithfulness, context_precision,
    context_recall)은 구조적 출력을 엄격하게 요구하는데, 이 데모의 판정 모델
    (Qwen2.5-7B-Instruct-AWQ)이 가끔 스키마와 다른 JSON 키로 응답해
    "output parser failed" 오류를 낸다(실측으로 확인됨). raise_exceptions가 기본 True라
    문항 하나만 파싱에 실패해도 배치 전체가 실패로 끝난다 — 그래서 배치가 실패하면 문항 하나씩
    나눠 재시도해, 실제로 파싱에 실패하는 문항만 제외하고 나머지의 평균을 낸다.
    """
    benchmark_id = f"ragas-eval-{track_id}-{metric}"
    ok, score = _run_eval_job(client, dataset_id, benchmark_id, metric)
    if ok:
        return round(score, 4)

    print(f"  [{metric}] 배치 평가 실패 — 문항별로 나눠 재시도합니다 (파싱 실패 문항만 제외)...")
    good_scores = []
    for i, row in enumerate(rows):
        row_dataset_id = f"{dataset_id}-row{i}"
        row_benchmark_id = f"{benchmark_id}-row{i}"
        _register_dataset(client, row_dataset_id, [row])
        ok, score = _run_eval_job(client, row_dataset_id, row_benchmark_id, metric)
        if ok:
            good_scores.append(score)

    if not good_scores:
        print(f"  [경고] {metric}: 모든 문항이 파싱 실패해 N/A로 표시합니다.")
        return None

    print(f"  [{metric}] {len(good_scores)}/{len(rows)}건 성공 (파싱 실패 {len(rows) - len(good_scores)}건 제외)")
    return round(sum(good_scores) / len(good_scores), 4)


def run_ragas_eval(client, track_id: str, rows: list[dict]) -> dict[str, float | None]:
    dataset_id = f"ragas-eval-{track_id}"
    _register_dataset(client, dataset_id, rows)

    scores: dict[str, float | None] = {}
    for metric in SCORING_FUNCTIONS:
        scores[metric] = run_one_metric(client, dataset_id, rows, track_id, metric)
    return scores


def main() -> None:
    print_header("Ragas 인라인 평가 — pgvector / FAISS / Qdrant 비교")

    rows_table = []
    for label, env_var, track_id, search_mode in TRACKS:
        print(f"\n[{label}] 검색+답변 생성 중 (질문 {len(EVAL_QUESTIONS)}건)...")
        client = client_for(env_var)
        vs_id = vector_store_id_for(client)
        rows = build_dataset_rows(client, vs_id, search_mode)

        print(f"[{label}] Ragas 평가 실행 중 (LLM-as-judge 호출 포함, 시간이 걸릴 수 있습니다)...")
        scores = run_ragas_eval(client, track_id, rows)
        rows_table.append(
            [label]
            + [
                "N/A" if scores.get(m) is None else f"{scores[m]:.4f}"
                for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
            ]
        )

    print()
    print(
        tabulate(
            rows_table,
            headers=["트랙", "Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"],
        )
    )
    print(
        "\n참고: N/A는 해당 메트릭의 모든 문항에서 LLM-as-judge 구조적 출력 파싱이 판정 모델"
        f"({MODEL_NAME})에서 실패한 경우입니다 (문항 일부만 실패하면 나머지의 평균으로 표시됩니다)."
    )


if __name__ == "__main__":
    main()
