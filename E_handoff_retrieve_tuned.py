# [셀 역할] (E 통합본용) 튜닝된 설정으로 retrieve_detailed / retrieve 재정의 — 인자·반환 형식은 통합본과 동일
# 아래 값은 D 튜닝 v2.1 실행 결과(outputs/D_tuning_v2_result.json의 chosen_config)다.
# 이 노트북 안에서는 방금 고른 CHOSEN을 쓰고, 통합본에 붙이면 아래 고정값을 쓴다.
TUNED_FROM_D = dict(mode="rank", rrf_w=0.7, dense_w=0.3, min_rerank=0.1, max_per_topic=None, rr_instr="team", q_instr=True)
TUNED = dict(CHOSEN) if "CHOSEN" in globals() else TUNED_FROM_D
if "CHOSEN" in globals() and dict(CHOSEN) != TUNED_FROM_D:
    print("⚠ 이번 실행의 최종 설정이 TUNED_FROM_D와 다릅니다. E에게 넘기기 전에 TUNED_FROM_D 값을 이번 결과로 고치세요:", dict(CHOSEN))

if TUNED["rr_instr"] != "team":
    RERANK_INSTRUCTION = {
        "official": "Given a web search query, retrieve relevant passages that answer the query",
        "audit_v2": ("Given a question about Samsung Electronics' audit reports (2016-2025), judge whether the passage "
                     "contains facts, dates, amounts, management policies or sensitivity tables that help answer it."),
    }[TUNED["rr_instr"]]
    _rerank_cache.clear()

_TUNED_Q_PREFIX = ("Instruct: Given a question about Samsung Electronics' audit reports, "
                   "retrieve passages that answer it\nQuery: ")

def _dense_tuned(query, k, year):
    if not TUNED["q_instr"]:
        return dense_search(query, k, year)
    vec = embed_model._client.encode([_TUNED_Q_PREFIX + query], normalize_embeddings=True)[0].tolist()
    expr = None if year is None else f"year == {int(year)}"
    return [(d, float(s)) for d, s in vector_db.similarity_search_with_score_by_vector(vec, k=k, expr=expr)]

def _topic(section):
    return re.sub(r"\s*(\d+\.|[가-하]\.)\s*|\s*:\s*", "", section)

def retrieve_detailed(query, each_k=30, final_top_k=10, rrf_weight=None, rerank_weight=None, c=60, year=None,
                      min_keep=3):
    # 1) Dense  2) BM25  3) RRF(dense_w)  4) Reranker  5) 결합(rank 또는 score)  6) 리랭커 하한·주제당 연도 제한
    rrf_w = TUNED["rrf_w"] if rrf_weight is None else rrf_weight
    rr_w = (1 - rrf_w) if rerank_weight is None else rerank_weight
    cands = reciprocal_rank_fusion(_dense_tuned(query, each_k, year), bm25_search(query, each_k, year), c=c,
                                   dense_weight=TUNED["dense_w"], bm25_weight=1 - TUNED["dense_w"])
    ranked = fuse_ranks(rerank_documents(query, cands), rrf_w, rr_w, c)          # rrf_rank·rerank_rank 계산
    if TUNED["mode"] == "score":
        ranked = sorted(ranked, key=lambda x: (-round(x["rerank_score"], 6), -x["rrf_score"],
                                               int(x["doc"].metadata["chunk_id"])))
        for x in ranked:
            x["combined_score"] = x["rerank_score"]
    out, years_by_topic = [], defaultdict(set)
    for x in ranked:
        if final_top_k is not None and len(out) >= final_top_k:
            break
        if x["rerank_score"] < TUNED["min_rerank"] and len(out) >= min_keep:
            continue
        m = x["doc"].metadata
        tk = _topic(m["section"])
        if TUNED["max_per_topic"] and m["year"] not in years_by_topic[tk] and len(years_by_topic[tk]) >= TUNED["max_per_topic"]:
            continue
        years_by_topic[tk].add(m["year"])
        out.append(x)
    return out

def retrieve(query, each_k=30, final_top_k=8, rrf_weight=None, rerank_weight=None):
    # E 단계 호환 인터페이스: (Document, origin, combined_score)
    return [(x["doc"], "+".join(o for o in ("dense", "bm25") if o in x["origins"]), x["combined_score"])
            for x in retrieve_detailed(query, each_k, final_top_k, rrf_weight, rerank_weight)]

print("튜닝 설정 적용:", TUNED)
EXPECTED_TOP = {"Q1": [673, 149, 404, 147, 405, 402, 403, 148], "Q2": [401, 672, 933, 253, 1]}   # D 튜닝 실행 결과
for qid, q in QUESTIONS.items():
    ids = [int(d.metadata["chunk_id"]) for d, _, _ in retrieve(q)]
    check = "" if qid not in EXPECTED_TOP else (" → D 결과와 일치" if ids == EXPECTED_TOP[qid] else " → D 결과와 다름(설정·DB 확인)")
    print(qid, ids, check)
