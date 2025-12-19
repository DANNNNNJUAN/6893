import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from typing import List, Dict, Any

CHROMA_DIR = "/burg/stats/users/kj2712/6893/chromadb"
COLLECTION_NAME = "10k_item1"
EMB_MODEL_NAME = "BAAI/bge-small-en-v1.5"

LMDEPLOY_BASE_URL = "http://127.0.0.1:23333/v1"
LMDEPLOY_API_KEY = "EMPTY"

DEFAULT_TOP_K = 5

print("Loading Chroma collection...")

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMB_MODEL_NAME
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn,
)

print("Chroma loaded.")

llm_client = OpenAI(
    api_key=LMDEPLOY_API_KEY,
    base_url=LMDEPLOY_BASE_URL,
)

model_list = llm_client.models.list()
LMDEPLOY_MODEL_NAME = model_list.data[0].id
print("Using lmdeploy model:", LMDEPLOY_MODEL_NAME)


def retrieve_contexts(question: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    ids = results["ids"][0]
    contexts: List[Dict[str, Any]] = []
    for i, text in enumerate(docs):
        ctx = {
            "id": ids[i],
            "text": text,
            "metadata": metas[i],
        }
        contexts.append(ctx)
    return contexts


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    context_strs = []
    for i, c in enumerate(contexts):
        meta = c["metadata"]
        header = (
            f"[{i}] CIK={meta.get('cik')}, "
            f"year={meta.get('year')}, "
            f"source={meta.get('source_file')}"
        )
        context_strs.append(header + "\n" + c["text"])
    full_context = "\n\n".join(context_strs)
    prompt = f"""You are a professional financial assistant AI.

[User Question]
{question}

[Retrieved Context]
{full_context}

Instructions:
1. Answer in English.
2. Use clear bullet points if appropriate.
3. Refer to the context chunks by index such as [0], [1] when citing.

Answer:
"""
    return prompt


def call_lmdeploy(prompt: str) -> str:
    resp = llm_client.chat.completions.create(
        model=LMDEPLOY_MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a helpful financial assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def rag_answer(question: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    contexts = retrieve_contexts(question, top_k=top_k)
    prompt = build_prompt(question, contexts)
    answer = call_lmdeploy(prompt)
    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }


# ✅ 只定义一次 app，并在这个 app 上挂 CORS 和路由
app = FastAPI(title="10-K RAG with lmdeploy backend")

# ⭐ 允许来自前端的跨域请求
origins = [
    "http://localhost:5173",  # 本地 Vite 前端
    # 以后前端部署到别的域名，再加
    # "https://your-frontend-domain.com",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,     # 开发阶段也可以 ["*"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RAGRequest(BaseModel):
    question: str
    top_k: int = DEFAULT_TOP_K


class RAGResponse(BaseModel):
    question: str
    answer: str
    contexts: List[Dict[str, Any]]


@app.post("/rag", response_model=RAGResponse)
def rag_endpoint(req: RAGRequest):
    result = rag_answer(req.question, top_k=req.top_k)
    return RAGResponse(**result)


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    # 本地想玩 CLI 可以用这段；在 HPC 上用 uvicorn rag_lmdeploy:app 时不会执行
    print("10-K RAG (lmdeploy backend) CLI mode")
    while True:
        try:
            q = input("\nEnter your question (q to quit): ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in {"q", "quit", "exit"}:
            break
        print("\nRunning retrieval and generation...\n")
        res = rag_answer(q, top_k=5)
        print("Answer:")
        print(res["answer"])
        print("\nContexts:")
        for i, ctx in enumerate(res["contexts"]):
            meta = ctx["metadata"]
            print(
                f"[{i}] CIK={meta.get('cik')}, "
                f"year={meta.get('year')}, "
                f"source={meta.get('source_file')}, "
                f"chunk_index={meta.get('chunk_index')}"
            )
            print(ctx["text"][:200].replace("\n", " ") + "...")
