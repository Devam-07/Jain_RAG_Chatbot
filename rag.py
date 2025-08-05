# rag.py - Memory optimized version
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from huggingface_hub import InferenceClient
import requests
import gc
import os

# Optimize memory usage
os.environ["TOKENIZERS_PARALLELISM"] = "false"

url = "https://api-inference.huggingface.co/models/meta-llama/Llama-3.1-8B"
token = "HUGGINGFACETOKEN"

# Global variables to avoid reloading
_embedding_function = None
_db = None

def get_embedding_function():
    """Get embedding function (cached)"""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}  # Force CPU to save memory
        )
    return _embedding_function

def get_database():
    """Get database connection (cached)"""
    global _db
    if _db is None:
        embedding_function = get_embedding_function()
        _db = Chroma(
            persist_directory="chroma", 
            embedding_function=embedding_function, 
            collection_name="my_collection"
        )
    return _db

def huggingFaceHub(query):
    try:
        client = InferenceClient()
        completion = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V3-0324",
            messages=[
                {
                    "role": "user",
                    "content": f"{query}"
                }
            ],
            max_tokens=800,  # Reduced from 5000
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"LLM Error: {e}")
        return None

def get_relevant_context(query_text):
    """
    Retrieve relevant context from the Chroma database
    Returns context string or None if no results
    """
    try:
        db = get_database()
        retriever = db.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": 1}  # Reduced from 3 to save memory
        )
        
        results = retriever.invoke(query_text)
        
        if len(results) == 0:
            return None
            
        # Take only the first result to save memory
        context = results[0].page_content
        
        # Clean up
        gc.collect()
        
        return context
        
    except Exception as e:
        print(f"Error retrieving context: {e}")
        return None

def query_llm(context, query_text):
    """
    Query the LLM with context and user question
    Returns the LLM response
    """
    try:
        # Shorter prompt to save memory
        prompt_template = f"""Answer based on this context about Jainism:

Context: {context[:1000]}  # Limit context length

Question: {query_text}"""
        
        response = huggingFaceHub(prompt_template)
        
        # Clean up
        gc.collect()
        
        return response
        
    except Exception as e:
        print(f"Error querying LLM: {e}")
        return None

# ORIGINAL MAIN FUNCTION (for testing)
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
