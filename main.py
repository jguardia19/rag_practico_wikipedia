import os
import chromadb
from dotenv import load_dotenv
import wikipedia
import textwrap
from langchain_text_splitters import RecursiveCharacterTextSplitter

from google import genai
from google.genai import types


load_dotenv()  # carga .env del directorio actual

# client chroma
chroma_client = chromadb.Client()
collection_re = chroma_client.get_or_create_collection("roman-empire")

API_KEY = os.getenv("GEMINI_API_KEY")


#probamos wikipedia
re = wikipedia.page("Roman Empire")


def chuck_text_with_overlap(text, chunk_size=500, chunk_overlap=100):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    return chunks

# chunks
re_chunks = chuck_text_with_overlap(re.content)

# client genai
client = genai.Client(api_key=API_KEY)

# embeddings 
re_embeddings = client.models.embed_content(
    model='gemini-embedding-001',
    contents=re_chunks[0:20],
    config=types.EmbedContentConfig(task_type='RETRIEVAL_DOCUMENT')
)

embeddings = [e.values for e in re_embeddings.embeddings]

re_documents = re_chunks[0:20]
ids = [f"id_{i}" for i in range(len(re_documents))]


collection_re.add(
    ids=ids,
    embeddings=embeddings,
    documents=re_documents
)

question = "How did the Roman Empire transition from the Roman Republic to the Empire, and what key changes did this transition bring to Roman government?"
q_resp = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[question],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
)
q_embedding = q_resp.embeddings[0].values

results = collection_re.query(
    query_embeddings=[q_embedding],
    n_results=4,
    include=["documents", "metadatas", "distances"]
)



def generate_rag_response(query, relevant_context):
    context_str = "\n".join(relevant_context)
    prompt = textwrap.dedent(f"""

    Contexto:
    {context_str}

    Pregunta: {query}

    Respuesta:

    Intrucciones:
    responde muy tecnico y como especialista del tema
    Usa solo la informacion del contexto para responder al usuario
    Traduceme la respuesta a español.
    """)
    response = client.models.generate_content(model='gemma-3-1b-it', contents= prompt)

    return response.text


res = generate_rag_response(question, results['documents'][0])

print(res)