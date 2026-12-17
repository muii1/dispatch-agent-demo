# agent.py — 宇树E1 demo 第二块：派车 Agent（压缩版：只跑通「正常派车」一个场景）
# 保存位置：桌面，和 qa.py / chunks.pkl / .env 同一层。运行：python agent.py
# 不用装新包：只用今天已装好的 numpy / sentence-transformers / openai / python-dotenv。
# 不用 faiss：qa.py 已证实 faiss 和 API 调用同进程会 segfault，这里沿用 numpy 余弦相似度。
# 演示数据一律合成样例：真实站点清单与 1,131 条乘客记录不进仓库、不进代码。

import json
import os
import pickle
import re

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

chunks = pickle.load(open("chunks.pkl", "rb"))
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
vecs = np.array(model.encode(chunks, normalize_embeddings=True), dtype="float32")


def retrieve(q, k=3):
    qv = np.array(model.encode([q], normalize_embeddings=True), dtype="float32")
    sims = vecs @ qv[0]
    idx = np.argsort(-sims)[:k]
    return [(float(sims[i]), chunks[i]) for i in idx]


def lookup_rule(question):
    """工具 3：查规则（走 RAG，带出处），复用 qa.py 已跑通的写法。"""
    hits = retrieve(question, k=3)
    ctx = "\n\n".join(f"[资料{i + 1}] {c}" for i, (_, c) in enumerate(hits))
    prompt = (
        "只根据下面资料回答问题，不要编造资料里没有的内容。回答末尾注明用到的资料编号。\n\n"
        f"资料：\n{ctx}\n\n问题：{question}"
    )
    r = client.chat.completions.create(
        model="deepseek-chat", messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content


def lookup_station(name):
    """工具 1：查站点/线路。
    语料里没有具名站点清单（真实站点不进仓库），所以：
    - 名字里带「枢纽」的，按演示设定视为前 10 主要枢纽之一（合成样例）；
    - 否则在语料里找这个名字，找不到就如实说语料里没有、按非枢纽处理。
    """
    hub_facts = "前 10 站点占乘降量约 69%，约 87% 的请求以其为起终点；全网 126 站、2 台车、定员 8 名。"
    if "枢纽" in name:
        return {"station": name, "is_hub": True,
                "note": "演示设定：该站为前 10 主要枢纽之一（合成样例）。依据：" + hub_facts}
    found = [c for c in chunks if name in c]
    if found:
        return {"station": name, "is_hub": False,
                "note": "语料中提到该站；未说明是前 10 枢纽，按非枢纽处理（即时派车）。"}
    return {"station": name, "is_hub": False,
            "note": "语料里没有这站（真实站点清单不进仓库），按非枢纽处理：即时派车。"}


# 演示用等待列表：合成样例，不是真实请求。第一阶段能不能凑单，就看它。
DEMO_WAITING = [
    {"origin": "枢纽站 A", "destination": "集落方向", "passengers": 2},
]


def simulate_dispatch(origin, destination, time, passengers, is_hub):
    """工具 2：模拟配车（简化两阶段匹配）。
    只复用论文已核实的方法与数字；输出是简化模拟，不是生产指标。
    """
    capacity = 8
    if passengers > capacity:
        return {"decision": "无法派车",
                "reason": f"人数 {passengers} 超过单车定员 {capacity} 名，需分两车或分批（演示口径）。"}
    if not is_hub:
        return {"decision": "已派车（方针 A：即时派车）",
                "vehicle": "车辆 1", "passengers": passengers,
                "wait": "约 4.35 分钟（论文表 1：方针 A 在需求×1 时平均等待时间）",
                "basis": "非枢纽请求不设缓冲，直接按发生顺序派车。"}
    same = [w for w in DEMO_WAITING
            if w["origin"].replace(" ", "") == origin.replace(" ", "")]
    if same:
        total = passengers + sum(w["passengers"] for w in same)
        return {"decision": "已派车（方针 B：枢纽集约，第一阶段匹配成功）",
                "vehicle": "车辆 1",
                "passengers": f"{passengers} 人 + 同向 {same[0]['passengers']} 人拼车，共 {total} 人",
                "wait": "300 秒缓冲内凑单即派车；论文表 1：方针 B 在需求×1 时平均等待 6.16 分钟",
                "basis": "枢纽相关请求设 300 秒缓冲；同方向需求达 2 件即第一阶段确定派车。"}
    return {"decision": "已派车（方针 B：第二阶段，缓冲超时后单独派车）",
            "vehicle": "车辆 1", "passengers": passengers,
            "wait": "300 秒缓冲超时后派车；论文表 1：方针 B 平均等待 6.16 分钟（×1）",
            "basis": "第一阶段未凑到同向请求，等计时器超时再单独派车。"}


def parse_intent(text):
    """意图解析：抽出发站 / 到站 / 时间 / 人数 4 个槽位。LLM 失败时用正则兜底人数。"""
    prompt = (
        "从下面这句派车请求里抽出 4 个槽位，只输出 JSON，不要多余文字：\n"
        '{"origin": "出发站", "destination": "到达站", "time": "出发时间", "passengers": 人数（数字）}\n\n'
        f"请求：{text}"
    )
    try:
        r = client.chat.completions.create(
            model="deepseek-chat", messages=[{"role": "user", "content": prompt}]
        )
        m = re.search(r"\{.*\}", r.choices[0].message.content, re.S)
        data = json.loads(m.group(0))
        data["passengers"] = int(data["passengers"])
        return data
    except Exception:
        m = re.search(r"(\d+)\s*人", text)
        return {"origin": "未解析", "destination": "未解析", "time": "未解析",
                "passengers": int(m.group(1)) if m else None,
                "parse_note": "LLM 解析失败，用正则兜底；请检查槽位。"}


def run_request(text, verbose=True):
    """编排：意图解析 → 查规则 → 查站点 → 模拟配车 → 结论。缺槽位时一次追问一个。"""
    def log(*a):
        if verbose:
            print(*a)

    log("=" * 40)
    log("请求：", text)
    intent = parse_intent(text)
    log("[1/4] 意图解析：", intent)
    missing = [k for k in ("origin", "destination", "time", "passengers")
               if not intent.get(k) or intent.get(k) == "未解析"]
    if missing:
        log("→ 缺信息，追问（一次只问一个，先问第一个）：", missing[0])
        return {"status": "待确认", "missing": missing, "intent": intent}
    rule = lookup_rule("枢纽相关预约的派车规则是什么？300 秒缓冲和两阶段匹配怎么走？")
    log("[2/4] 查规则 lookup_rule：\n", rule)
    st_from = lookup_station(intent["origin"])
    st_to = lookup_station(intent["destination"])
    log("[3/4] 查站点 lookup_station：", st_from, "|", st_to)
    # 论文 §3.2 空间过滤：起终点任一包含主要枢纽即走枢纽集约逻辑。
    is_hub = st_from["is_hub"] or st_to["is_hub"]
    dispatch = simulate_dispatch(intent["origin"], intent["destination"],
                                 intent["time"], int(intent["passengers"]), is_hub)
    log("[4/4] 模拟配车 simulate_dispatch：", dispatch)
    conclusion = f"{dispatch['decision']}：{dispatch.get('vehicle', '')}，{dispatch.get('passengers', '')}；{dispatch.get('wait', '')}"
    log("结论：", conclusion)
    return {"status": "已派车", "intent": intent, "rule": rule,
            "station_from": st_from, "station_to": st_to,
            "dispatch": dispatch, "conclusion": conclusion}


if __name__ == "__main__":
    run_request("明早 8 点从枢纽站 A 到 B 站，3 个人")
