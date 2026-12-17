import glob, pickle
import numpy as np
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
# 读语料
texts = []
for path in sorted(glob.glob('corpus/*.md')):
    with open(path, encoding='utf-8') as f:
        texts.append(f.read())
full = '\n\n'.join(texts)
print('语料总字数:', len(full))

# 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=50)
chunks = splitter.split_text(full)
print('切分块数:', len(chunks))

# 向量
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
vecs = np.array(model.encode(chunks, normalize_embeddings=True), dtype='float32')
print('向量形状:', vecs.shape)

# 存索引
index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
faiss.write_index(index, 'index.faiss')
with open('chunks.pkl', 'wb') as f:
    pickle.dump(chunks, f)
print('完成')