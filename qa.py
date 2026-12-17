import os, pickle
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()
client = OpenAI(api_key=os.environ['DEEPSEEK_API_KEY'], base_url='https://api.deepseek.com')

chunks = pickle.load(open('chunks.pkl', 'rb'))
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
vecs = np.array(model.encode(chunks, normalize_embeddings=True), dtype='float32')

def ask(q, k=3):
    qv = np.array(model.encode([q], normalize_embeddings=True), dtype='float32')
    sims = vecs @ qv[0]
    ids = [np.argsort(-sims)[:k]]
    ctx = '\n\n'.join(f'[资料{i+1}] {chunks[j]}' for i, j in enumerate(ids[0]))
    prompt = f"""只根据下面资料回答问题，不要编造资料里没有的内容。回答末尾注明用到的资料编号。

资料：
{ctx}

问题：{q}"""
    r = client.chat.completions.create(model='deepseek-chat',
        messages=[{'role': 'user', 'content': prompt}])
    print(r.choices[0].message.content)
    print('\n--- 引用原文 ---')
    for i, j in enumerate(ids[0]):
        print(f'[资料{i+1}] {chunks[j][:80]}...')

ask('配车时为什么要设置300秒缓冲？')