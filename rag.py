from huggingface_hub import InferenceClient
import os
import requests

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "my_collection")
DEFAULT_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))

_pinecone_index = None
_chroma_collection = None


def _get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is not None:
        return _pinecone_index

    from pinecone import Pinecone

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY value not set")
    api_key = api_key.strip()

    pc = Pinecone(api_key=api_key)
    _pinecone_index = pc.Index("jain-chatbot")
    return _pinecone_index


def _get_chroma_collection():
    global _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection

    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    _chroma_collection = client.get_collection(CHROMA_COLLECTION)
    return _chroma_collection


def _embed_query_hf(query_text: str) -> list:
    hf_token = os.getenv("HUGGINGFACETOKEN")
    url = (
        "https://router.huggingface.co/hf-inference/models/"
        "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
    )
    headers = {"Authorization": f"Bearer {hf_token}"}
    response = requests.post(
        url,
        headers=headers,
        json={"inputs": query_text, "options": {"wait_for_model": True}},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def _retrieve_from_pinecone(query_text: str, top_k: int) -> list[str]:
    query_embedding = _embed_query_hf(query_text)
    pinecone_index = _get_pinecone_index()
    results = pinecone_index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
    )
    if not results.get("matches"):
        return []
    return [match["metadata"]["text"] for match in results["matches"]]


def _retrieve_from_chroma(query_text: str, top_k: int) -> list[str]:
    collection = _get_chroma_collection()
    results = collection.query(query_texts=[query_text], n_results=top_k)
    documents = results.get("documents", [[]])[0]
    return [doc for doc in documents if doc]


def retrieve_chunks(query_text: str, top_k: int | None = None) -> list[str]:
    """Return ranked chunk texts for a query using the configured retrieval backend."""
    if not query_text.strip():
        return []

    backend = os.getenv("RETRIEVAL_BACKEND", "pinecone").lower()
    k = top_k or DEFAULT_TOP_K
    if backend == "chroma":
        return _retrieve_from_chroma(query_text, k)
    if backend == "pinecone":
        return _retrieve_from_pinecone(query_text, k)
    raise ValueError(f"Unsupported RETRIEVAL_BACKEND: {backend}")


def huggingFaceHub(query):
    hf_token = os.getenv("HUGGINGFACETOKEN")
    client = InferenceClient(token=hf_token)
    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3-0324",
        messages=[
            {
                "role": "user",
                "content": f"{query}",
            }
        ],
        max_tokens=1000,
    )
    return completion.choices[0].message.content


def get_relevant_context(query_text, top_k: int | None = None):
    try:
        chunks = retrieve_chunks(query_text, top_k=top_k)
        if not chunks:
            return ""
        return "\n\n---\n\n".join(chunks)
    except Exception as e:
        print(f"Error retrieving context: {e}")
        return ""


def query_llm(context, query_text):
    try:
        prompt_template = f"""You are a chatbot that responds to Jain inquiries. Please answer the question based only on the given context. If the given context does not contain the information, do not answer the question. 
                           Context: {context}
                           Question: {query_text}"""
        response = huggingFaceHub(prompt_template)
        return response
    except Exception as e:
        print(f"Error querying LLM: {e}")
        return None


def main():
    query_text = input("What do you want to query? ")
    context = get_relevant_context(query_text)
    if not context:
        print("No results")
        return
    response = query_llm(context, query_text)
    print(response)


if __name__ == "__main__":
    main()
