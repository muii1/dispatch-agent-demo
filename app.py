# app.py — 宇树E1 demo 第三块：FastAPI 封口（/health + /chat）
# 保存位置：桌面，和 agent.py 同一层。先装：pip install fastapi uvicorn（纯 Python 包，不编译）
# 启动：uvicorn app:app --reload
# 验证：curl http://127.0.0.1:8000/health
#      curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
#        -d '{"message": "明早 8 点从枢纽站 A 到 B 站，3 个人"}'

import agent
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="需求响应交通调度助手 demo")


@app.get("/health")
def health():
    return {"status": "ok"}


class ChatIn(BaseModel):
    message: str


@app.post("/chat")
def chat(body: ChatIn):
    return agent.run_request(body.message, verbose=False)
