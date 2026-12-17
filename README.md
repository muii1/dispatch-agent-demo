# 需求响应交通调度助手 Demo

基于长崎县东彼杵町需求响应交通（デマンド交通）真实运行研究的 LLM Agent + RAG 演示项目。研究系统已实际投入使用，论文发表于 DEIM 2026（第一作者）。

## 背景

东彼杵町地形多山、老龄化严重，固定线路公交入不敷出、频次低。需求响应交通根据预约订单动态派车，减少不必要的路线。分析约 13 个月 1,131 条真实运行数据发现：前 10 站点占乘降量约 69%，约 87% 请求以其为起终点。据此提出枢纽集约型配车逻辑：枢纽相关请求设 300 秒等待缓冲促成同向拼车，两阶段匹配（同向需求达 2 件即派车，超时单独派车）。Python + SUMO 40 组对比实验中，提案手法配车成功率 100%（FCFS 高需求时降至 98.5%/99.8%）。

## 功能

1. **RAG 问答**（qa.py）：语料切分 + BGE 向量检索 + DeepSeek 带引用回答调度规则问题。
2. **派车 Agent**（agent.py）：意图解析 → 查规则 lookup_rule → 查站点 lookup_station → 模拟配车 simulate_dispatch，四步工具调用链。
3. **FastAPI 服务**（app.py）：/health 健康检查，/chat 派车接口。

## 运行

```bash
pip install fastapi uvicorn
python ingest.py        # 生成 chunks.pkl 索引
python qa.py            # RAG 问答
python agent.py         # 派车 Agent 演示
uvicorn app:app --reload
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message": "明早 8 点从枢纽站 A 到 B 站，3 个人"}'
```

## 说明

演示语料为合成样例，真实站点清单与乘客数据不进仓库。SUMO 为交通仿真器。评估数字均来自论文实验，未包装为生产指标。
