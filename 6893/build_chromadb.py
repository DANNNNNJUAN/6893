import os
from pathlib import Path
from typing import Dict, List

import chromadb
from chromadb.utils import embedding_functions

# ========= 配置区域 =========

# 你的 10K_item1 解压路径
DATA_ROOT = Path("/burg/stats/users/kj2712/6893/10K_item1/item1")  # TODO: 换成你的实际路径

# Chroma 持久化目录
CHROMA_DIR = "/burg/stats/users/kj2712/6893/chromadb"

# 每个 chunk 的字符长度和重叠
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

# 批量写入的 batch 大小（按 chunk 数）
BATCH_SIZE = 1000

# 选一个英文通用/金融表现都不错且速度还行的 embedding 模型
EMB_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# 如果服务器没网，可以把这里换成本地模型路径，比如 "/mnt/models/bge-small-en-v1.5"


# ========= 步骤 1：遍历 10K_item1 文本 =========

def iter_docs_from_year_dirs(root: Path):
    """
    遍历:
    root/
      2017/
        0000002969-17-000039.txt
        ...
      2018/
        ...
    返回一个个文档 dict: {id, text, cik, year, source_file, ...}
    """
    for year_dir in sorted(root.iterdir()):
        if not year_dir.is_dir():
            continue
        year = year_dir.name  # '2017'

        # 如果你只想要部分年份，可以在这里筛选：
        # if int(year) < 2010:  # 比如只要 2010 之后的
        #     continue

        for fpath in sorted(year_dir.glob("*.txt")):
            fname = fpath.name  # 0000002969-17-000039.txt
            base = fname.rsplit(".", 1)[0]
            parts = base.split("-")

            cik = parts[0] if parts else None
            year_two_digit = parts[1] if len(parts) > 1 else None
            accession = base  # 不带扩展名的完整 id

            text = fpath.read_text(encoding="utf-8", errors="ignore")

            yield {
                "id": accession,
                "text": text,
                "cik": cik,
                "year": int(year),
                "year_two_digit": year_two_digit,
                "source_file": str(fpath),
            }


# ========= 步骤 2：简单按字符切块 =========

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks = []
    n = len(text)
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk_size 必须大于 overlap")
    for i in range(0, n, step):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def iter_chunks(root: Path):
    """
    生成器：逐文档切块，返回 (chunk_id, chunk_text, metadata)
    """
    for doc in iter_docs_from_year_dirs(root):
        text = doc["text"]
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for idx, ch in enumerate(chunks):
            chunk_id = f"{doc['id']}_{idx}"
            metadata: Dict = {
                "cik": doc.get("cik"),
                "year": doc.get("year"),
                "source_file": doc.get("source_file"),
                "chunk_index": idx,
            }
            yield chunk_id, ch, metadata


# ========= 步骤 3：构建 / 写入 Chroma =========

def build_chroma():
    # 1) 创建 Chroma 持久化客户端
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 2) 定义 embedding 函数（使用 sentence-transformers）
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMB_MODEL_NAME
    )

    # 3) 获取 / 创建 collection
    collection = client.get_or_create_collection(
        name="10k_item1",
        embedding_function=embedding_fn,
        metadata={"description": "10-K Item 1 business section (CIK/year indexed)"}
    )

    # 4) 遍历 chunk，分批写入
    ids_batch: List[str] = []
    texts_batch: List[str] = []
    metas_batch: List[Dict] = []

    total_chunks = 0

    for cid, ctext, meta in iter_chunks(DATA_ROOT):
        ids_batch.append(cid)
        texts_batch.append(ctext)
        metas_batch.append(meta)
        total_chunks += 1

        if len(ids_batch) >= BATCH_SIZE:
            collection.add(
                ids=ids_batch,
                documents=texts_batch,
                metadatas=metas_batch,
            )
            print(f"已写入 {total_chunks} 个 chunks...")
            ids_batch, texts_batch, metas_batch = [], [], []

    # 把最后一批写进去
    if ids_batch:
        collection.add(
            ids=ids_batch,
            documents=texts_batch,
            metadatas=metas_batch,
        )
        print(f"已写入 {total_chunks} 个 chunks（全部完成）")

    print("Chroma 构建完毕，存放目录:", CHROMA_DIR)


# ========= 步骤 4：简单测试查询 =========

def test_query():
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMB_MODEL_NAME
    )

    collection = client.get_or_create_collection(
        name="10k_item1",
        embedding_function=embedding_fn,
    )

    query = "Describe the main business of the company related to iPhone in 2017."
    # 这里只是示例，你可以换成任何自然语言问题

    results = collection.query(
        query_texts=[query],
        n_results=3,
    )

    print("命中的 chunk 数:", len(results["ids"][0]))
    for i, doc_text in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        print("=" * 80)
        print(f"Top {i+1} | CIK={meta.get('cik')} | year={meta.get('year')}")
        print(doc_text[:800])  # 只打印前 800 字符看一下效果


if __name__ == "__main__":
    # 第一次运行：先构建向量库
    build_chroma()

    # 然后做一个简单查询测试
    test_query()
