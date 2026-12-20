"""P-D7/D8：RAG 检索离线评测核心指标算分器（Recall@K / MRR / P95 延迟，请亲手实现）。"""


def is_chunk_hit(chunk: dict, expected_doc_id: str, must_contain: list[str]) -> bool:
    """判断单条检索切片是否命中标准证据块（Golden Chunk）。

    设计原因：
        同一篇长规则（如 POL-3C-01 数码大表）会被切成多个切片，仅核对 doc_id 会把同篇无关行（如问 VR头显 搜出 手机）
        误判为命中，且 V0 丢表头的残缺行缺少列名无法支撑作答。因此必须同时满足：
        1. chunk 的 "doc_id" 等于 expected_doc_id（自动淘汰 POL-RISK-OLD 等废止旧规）；
        2. must_contain 列表中的每一个子串都出现在 chunk 的 "text" 中。

    入参真值示例：
        chunk = {"doc_id": "POL-FRESH-01", "text": "| PLUS会员赔付比例 |\n| 20% - 40% | ... | 退实付金额的 60% |"}
        expected_doc_id = "POL-FRESH-01"
        must_contain = ["PLUS会员赔付比例", "20% - 40%", "60%"]

    返回真值示例：
        True  （若 doc_id 不符或缺少任一 must_contain 词则返回 False）
    """
    # 1. 检查 chunk.get("doc_id") 是否等于 expected_doc_id，不等直接返回 False
    # 2. 取出文本 text = chunk.get("text", "")，遍历 must_contain，只要有一个词不在 text 中就返回 False
    # 3. 全部通过返回 True
    if chunk.get("doc_id") != expected_doc_id:
        return False
    text=chunk.get("text","")
    for word in must_contain:
        if word not in  text:
            return False
    return True


def score_single_query(
    hits: list[dict],
    expected_doc_id: str,
    must_contain: list[str],
    k: int = 5,
) -> dict:
    """批改单道考题的前 k 条检索榜单，计算单题命中标志与倒数排名。

    入参真值示例：
        hits = [
            {"doc_id": "POL-3C-01", "text": "...智能手机..."},
            {"doc_id": "POL-3C-01", "text": "...已通电/已联网激活无质量问题...VR头显...不支持无理由..."},
        ]
        expected_doc_id = "POL-3C-01"
        must_contain = ["已通电/已联网激活无质量问题", "VR头显", "不支持无理由"]
        k = 5

    返回字典结构与真值示例（下游批测脚本靠这 3 个字段汇总总表并自动抓出 Bad Case）：
        命中示例（第 2 名首次命中）：
            {"hit": 1, "rr": 0.5, "first_hit_rank": 2}
        未命中示例（前 k 名均未命中）：
            {"hit": 0, "rr": 0.0, "first_hit_rank": None}
    """
    # 1. 只遍历前 k 条切片 hits[:k]（注意名次 rank 从 1 开始算，不是从 0 开始！）
    # 2. 调用上面的 is_chunk_hit 检查当前切片：一旦首次命中，立即返回 {"hit": 1, "rr": 1.0 / rank, "first_hit_rank": rank}
    # 3. 若前 k 条遍历完都未命中，返回 {"hit": 0, "rr": 0.0, "first_hit_rank": None}
    for idx,chunk in enumerate(hits[:k]):
        if is_chunk_hit(chunk,expected_doc_id,must_contain):
            return {"hit":1,"rr":1/(idx+1),"first_hit_rank":idx+1}
    return {"hit":0,"rr":0.0,"first_hit_rank":None}



def summarize_metrics(records: list[dict], latencies_ms: list[float]) -> dict:
    """汇总整套考卷全部正样本的 Recall@5、MRR、平均耗时与 P95 耗时。

    入参真值示例：
        records = [
            {"hit": 1, "rr": 0.5, "first_hit_rank": 2},
            {"hit": 1, "rr": 1.0, "first_hit_rank": 1},
            {"hit": 0, "rr": 0.0, "first_hit_rank": None},
        ]
        latencies_ms = [120.0, 95.0, 260.0]

    返回字典结构与真值示例（四舍五入保留 4 位小数，耗时保留 1 位小数）：
        {
            "count": 3,
            "recall_at_5": 0.6667,
            "mrr": 0.5,
            "avg_ms": 158.3,
            "p95_ms": 260.0,
        }
    """
    # 1. 空保护：若 records 为空，返回 {"count": 0, "recall_at_5": 0.0, "mrr": 0.0, "avg_ms": 0.0, "p95_ms": 0.0}
    # 2. 累加 records 中所有元素的 "hit" 和 "rr"，分别除以总题数 n = len(records)，用 round(..., 4) 保留 4 位小数
    # 3. 计算延迟（若 latencies_ms 非空）：
    #    - avg_ms = round(总耗时 / len(latencies_ms), 1)
    #    - p95_ms：将 latencies_ms 从小到大排序得到 sorted_lat，取下标 idx = int(0.95 * (len(sorted_lat) - 1)) 处的值 round(..., 1)
    # 4. 按上方约定键名返回汇总字典
    if not  records:
        return {"count":0,"recall_at_5":0.0,"mrr":0.0,"avg_ms":0.0,"p95_ms":0.0} 
    hit=0
    rr=0.0
    for record in records:
        hit+=record["hit"]
        rr+=record["rr"]
        
    avg_hits=round(hit/len(records),4)
    avg_rr=round(rr/len(records),4)
    ms=0.0
    for i in latencies_ms:
        ms+=i
    avg_ms=round(ms/len(latencies_ms),1)
    sorted_lat=sorted(latencies_ms)
    p95idx=round(0.95*(len(sorted_lat)-1))
    
    p95_ms=round(sorted_lat[p95idx],1)
    return {"count":len(records),"recall_at_5":avg_hits,"mrr":avg_rr,"avg_ms":avg_ms,"p95_ms":p95_ms}
