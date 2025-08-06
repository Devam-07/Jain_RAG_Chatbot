from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
import os
from rag import get_relevant_context, query_llm, test_pinecone_connection

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Chatbot API",
    description="A chatbot API using RAG (Retrieval-Augmented Generation) with Pinecone",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://dynamic-cactus-17827d.netlify.app"],  
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    class Config:
        schema_extra = {
            "example": {
                "query": "What are the 5 Mahavrats in Jainism?"
            }
        }

class QueryResponse(BaseModel):
    response: str
    status: str = "success"

@app.on_event("startup")
async def startup_event():
    """Test Pinecone connection on startup"""
    logger.info("Starting up RAG Chatbot API...")
    try:
        if test_pinecone_connection():
            logger.info("Pinecone connection successful")
        else:
            logger.warning("Pinecone connection test failed")
    except Exception as e:
        logger.error(f"Startup error: {e}")

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {"message": "RAG Chatbot API is running with Pinecone!", "status": "healthy"}

@app.get("/health")
def health_check():
    """Health check for monitoring"""
    try:
        # Quick Pinecone connectivity test
        pinecone_status = test_pinecone_connection()
        return {
            "status": "healthy" if pinecone_status else "degraded",
            "pinecone_connected": pinecone_status
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}

@app.post("/query", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    """
    Process a user query using RAG with Pinecone
    """
    try:
        logger.info(f"Received query: {request.query[:100]}...")  # Log first 100 chars
        
        # Validate input
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        if len(request.query) > 1000:  # Reasonable limit
            raise HTTPException(status_code=400, detail="Query too long (max 1000 characters)")
        
        # Get context and generate response using Pinecone
        context = get_relevant_context(request.query)
        if not context:
            logger.warning("No relevant context found for query")
            return QueryResponse(
                response="I don't have enough information to answer that question. Could you try rephrasing or asking about something else related to Jainism?",
                status="no_context"
            )
        
        answer = query_llm(context, request.query)
        if not answer:
            logger.error("LLM returned empty response")
            return QueryResponse(
                response="I'm sorry, I couldn't generate a response. Please try again.",
                status="error"
            )
        
        logger.info("Successfully generated response using Pinecone")
        return QueryResponse(response=answer, status="success")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
