from sentence_transformers import SentenceTransformer  # Added missing import
from huggingface_hub import InferenceClient
import os
from pinecone import Pinecone
import requests

api_key = os.getenv("PINECONE_API_KEY")
if not api_key:
    raise ValueError("PINECONE_API_KEY value not set")
api_key = api_key.strip()
    
pc = Pinecone(api_key=api_key)
pinecone_index = pc.Index("jain-chatbot")


def huggingFaceHub(query):
    hf_token = os.getenv("HUGGINGFACETOKEN")
    client = InferenceClient(token=hf_token)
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
        hf_token = os.getenv("HUGGINGFACETOKEN")
        
        # Generate embedding for query using HF API
        url = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
        headers = {"Authorization": f"Bearer {hf_token}"}
        
        response = requests.post(url, headers=headers, json={"inputs": query_text, "options":{"wait_for_model":True}})
        query_embedding = response.json()
        
        # Search Pinecone
        results = pinecone_index.query(
            vector=query_embedding,
            top_k=5,
            include_metadata=True
        )
        
        # Format results
        if not results['matches']:
            return ""
            
        # Extract text from Pinecone results
        context = "\n\n---\n\n".join([match['metadata']['text'] for match in results['matches']])
        return context
        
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
