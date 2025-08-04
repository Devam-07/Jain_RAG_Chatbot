# main.py
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
import os
from rag import get_relevant_context, query_llm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Chatbot API",
    description="A chatbot API using RAG (Retrieval-Augmented Generation)",
    version="1.0.0"
)

# CORS middleware -
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend domain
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


@app.get("/")
def read_root():
    """Health check endpoint"""
    return {"message": "RAG Chatbot API is running!", "status": "healthy"}


@app.get("/health")
def health_check():
    """Health check for monitoring"""
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    """
    Process a user query using RAG
    """
    try:
        logger.info(f"Received query: {request.query[:100]}...")  # Log first 100 chars

        # Validate input
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        if len(request.query) > 1000:  # Reasonable limit
            raise HTTPException(status_code=400, detail="Query too long (max 1000 characters)")

        # Get context and generate response
        context = get_relevant_context(request.query)
        if not context:
            logger.warning("No relevant context found for query")
            return QueryResponse(
                response="I don't have enough information to answer that question. Could you try rephrasing or asking about something else?",
                status="no_context"
            )

        answer = query_llm(context, request.query)

        if not answer:
            logger.error("LLM returned empty response")
            return QueryResponse(
                response="I'm sorry, I couldn't generate a response. Please try again.",
                status="error"
            )

        logger.info("Successfully generated response")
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
