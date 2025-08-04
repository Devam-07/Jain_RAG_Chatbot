# rag.py
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from huggingface_hub import InferenceClient
import requests

url = "https://api-inference.huggingface.co/models/meta-llama/Llama-3.1-8B"
token = "HUGGINGFACETOKEN"


def huggingFaceHub(query):
    client = InferenceClient()
    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3-0324",
        messages=[
            {
                "role": "user",
                "content": f"{query}"
            }
        ],
        max_tokens=1000,
    )
    return completion.choices[0].message.content

def get_relevant_context(query_text):
    try:
        embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = Chroma(persist_directory="chroma", embedding_function=embedding_function, collection_name="my_collection")
        retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 4})

        results = retriever.invoke(query_text)

        if len(results) == 0:
            return None

        context = "\n\n---\n\n".join([doc.page_content for doc in results])
        return context

    except Exception as e:
        print(f"Error retrieving context: {e}")
        return None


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
