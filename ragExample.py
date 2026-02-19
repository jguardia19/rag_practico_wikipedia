import os
import hashlib
import textwrap
from dotenv import load_dotenv
import chromadb
import wikipedia
from langchain_text_splitters import RecursiveCharacterTextSplitter

from google import genai
from google.genai import types


load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# 1) Persistencia
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(
    name="roman-empire",
    metadata={"hnsw:space": "cosine"}
)

# 2) Cliente Gemini separado
genai_client = genai.Client(api_key=API_KEY)

def chunk_text(text, chunk_size=500, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)

def make_id(title, idx, chunk):
    raw = f"{title}::{idx}::{chunk}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()

def embed_texts(texts, task_type):
    resp = genai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [e.values for e in resp.embeddings]

def ingest_wikipedia(title: str, max_chunks=200, batch_size=32):
    page = wikipedia.page(title)
    chunks = chunk_text(page.content)[:max_chunks]

    ids = [make_id(title, i, c) for i, c in enumerate(chunks)]
    metas = [{
        "title": title,
        "source": "wikipedia",
        "url": page.url,
        "chunk_index": i
    } for i in range(len(chunks))]

    # Embeddings en batches (barato y estable)
    for start in range(0, len(chunks), batch_size):
        docs_batch = chunks[start:start+batch_size]
        ids_batch  = ids[start:start+batch_size]
        meta_batch = metas[start:start+batch_size]

        embs = embed_texts(docs_batch, task_type="RETRIEVAL_DOCUMENT")

        # OJO: si ya existen IDs, puede fallar. Para práctica, atrapamos error y seguimos.
        try:
            collection.add(
                ids=ids_batch,
                embeddings=embs,
                documents=docs_batch,
                metadatas=meta_batch
            )
            print(f"Indexados {start+len(ids_batch)}/{len(chunks)}")
        except Exception as e:
            # Si ya existían, seguimos sin romperte la práctica
            print("Skip batch (probablemente ya indexado):", str(e)[:120])

    print("✅ Ingest listo:", title)

def retrieve(query: str, k=4):
    q_emb = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    return res["documents"][0], res["metadatas"][0], res["distances"][0]

def rag_answer(query: str, k=4):
    docs, metas, dists = retrieve(query, k=k)

    context_str = "\n\n---\n\n".join([f"[{i+1}] {docs[i]}" for i in range(len(docs))])

    prompt = textwrap.dedent(f"""
    Eres un especialista técnico en historia romana.

    REGLAS:
    - Usa SOLO el contexto.
    - Si la respuesta no está en el contexto, responde: "No se encuentra en el contexto proporcionado."
    - Responde en español, con tono técnico y preciso.

    CONTEXTO:
    {context_str}

    PREGUNTA:
    {query}

    RESPUESTA:
    """)

    resp = genai_client.models.generate_content(
        model="gemma-3-1b-it",
        contents=prompt
    )

    sources = [{
        "rank": i+1,
        "distance": float(dists[i]),
        "url": metas[i].get("url"),
        "chunk_index": metas[i].get("chunk_index"),
    } for i in range(len(metas))]

    return resp.text, sources


if __name__ == "__main__":
    ingest_wikipedia("Roman Empire", max_chunks=200)

    question = "How did the Roman Empire transition from the Roman Republic to the Empire, and what key changes did this transition bring to Roman government?"
    answer, sources = rag_answer(question, k=4)

    print("\n=== RESPUESTA ===\n", answer)
    print("\n=== SOURCES ===")
    for s in sources:
        print(s)
