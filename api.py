"""
FinRAG API - FastAPI endpoints for querying and scoring

This module provides REST API endpoints for:
1. Querying the FinRAG system
2. Scoring stocks using ensemble methods

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
    
    # Or using the run script:
    python api.py
"""

import sys
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from finrag.utils import load_env_file
load_env_file()

from finrag import FinRAG, FinRAGConfig
from finrag.vectorstore import PathwayConfig
from finrag.scoring import EnsembleScorer, ScoringConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for FinRAG system
finrag_system = None
ensemble_scorer = None
scoring_config = None


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    question: str = Field(..., description="Question to ask the system", min_length=1)
    retrieval_method: Optional[str] = Field(
        "collapsed_tree",
        description="Retrieval method: 'tree_traversal' or 'collapsed_tree'"
    )
    top_k: Optional[int] = Field(10, description="Number of documents to retrieve", ge=1, le=50)


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    answer: str = Field(..., description="Generated answer")
    question: str = Field(..., description="Original question")
    retrieval_method: str = Field(..., description="Retrieval method used")
    retrieved_nodes: List[Dict[str, Any]] = Field(..., description="Retrieved node metadata")
    success: bool = Field(True, description="Whether the query was successful")


class ScoreRequest(BaseModel):
    """Request model for scoring endpoint."""
    ticker: str = Field(..., description="Stock ticker symbol (e.g., AAPL, TCS)", min_length=1)
    company_name: Optional[str] = Field(None, description="Company name for RAG queries")
    ticker_suffix: Optional[str] = Field("", description="Ticker suffix (e.g., '.NS' for NSE)")
    save_output: Optional[bool] = Field(True, description="Whether to save the score to JSON file")


class ScoreResponse(BaseModel):
    """Response model for scoring endpoint."""
    ticker: str
    company_name: str
    score: float = Field(..., description="Final score (0-100)")
    direction: str = Field(..., description="Bullish, Bearish, or Neutral")
    confidence: float = Field(..., description="Confidence percentage (0-100)")
    recommendation: str = Field(..., description="Investment recommendation")
    time_horizon: str = Field(..., description="Recommended time horizon")
    component_scores: Dict[str, float] = Field(..., description="Individual component scores")
    breakdown: Dict[str, Any] = Field(..., description="Detailed breakdown")
    success: bool = Field(True, description="Whether scoring was successful")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str
    system_loaded: bool
    scorer_initialized: bool
    tree_stats: Optional[Dict[str, Any]] = None


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    global finrag_system, ensemble_scorer, scoring_config
    
    logger.info("Starting FinRAG API...")
    
    # Initialize FinRAG system
    try:
        tree_path = Path("finrag_tree")
        if not tree_path.exists():
            logger.error(f"Tree not found at {tree_path}. Please run main.py --mode build first.")
            raise RuntimeError("FinRAG tree not built. Run: python main.py --mode build")
        
        logger.info("Loading FinRAG system...")
        config = FinRAGConfig()
        config.use_metadata_clustering = True
        config.verbose = False  # Reduce logging for API
        
        pathway_config = PathwayConfig(
            host="127.0.0.1",
            port=8754,
            dimension=1536,
            metric="cosine",
            index_type="usearch",
            enable_streaming=True
        )
        
        finrag_system = FinRAG(
            config=config,
            use_pathway=True,
            pathway_config=pathway_config
        )
        
        finrag_system.load(str(tree_path))
        logger.info("✓ FinRAG system loaded")
        
        # Initialize scoring components
        logger.info("Initializing ensemble scorer...")
        scoring_config = ScoringConfig()
        ensemble_scorer = EnsembleScorer(config=scoring_config)
        logger.info("✓ Ensemble scorer initialized")
        
        logger.info("API ready to serve requests!")
        
    except Exception as e:
        logger.error(f"Failed to initialize FinRAG: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down FinRAG API...")


# Create FastAPI app
app = FastAPI(
    title="FinRAG API",
    description="Financial RAG System with Pathway VectorStore - Query and Score Stocks",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "FinRAG API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "query": "/query",
            "score": "/score",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    system_loaded = finrag_system is not None
    scorer_initialized = ensemble_scorer is not None
    
    tree_stats = None
    if system_loaded:
        try:
            tree_stats = finrag_system.get_statistics()
        except Exception as e:
            logger.error(f"Error getting tree stats: {e}")
    
    return HealthResponse(
        status="healthy" if (system_loaded and scorer_initialized) else "unhealthy",
        system_loaded=system_loaded,
        scorer_initialized=scorer_initialized,
        tree_stats=tree_stats
    )


@app.post("/query", response_model=QueryResponse)
async def query_system(request: QueryRequest):
    """
    Query the FinRAG system with a question.
    
    Args:
        request: QueryRequest with question and optional parameters
        
    Returns:
        QueryResponse with answer and metadata
        
    Example:
        ```
        POST /query
        {
            "question": "What is Apple's latest revenue?",
            "retrieval_method": "collapsed_tree",
            "top_k": 10
        }
        ```
    """
    if finrag_system is None:
        raise HTTPException(status_code=503, detail="FinRAG system not initialized")
    
    try:
        logger.info(f"Query received: {request.question}")
        
        result = finrag_system.query(
            question=request.question,
            retrieval_method=request.retrieval_method,
            top_k=request.top_k
        )
        
        return QueryResponse(
            answer=result.get("answer", "No answer generated"),
            question=request.question,
            retrieval_method=result.get("retrieval_method", request.retrieval_method),
            retrieved_nodes=result.get("retrieved_nodes", []),
            success=True
        )
        
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/score", response_model=ScoreResponse)
async def score_stock(request: ScoreRequest):
    """
    Score a stock using ensemble method.
    
    Args:
        request: ScoreRequest with ticker and optional company name
        
    Returns:
        ScoreResponse with comprehensive stock score
        
    Example:
        ```
        POST /score
        {
            "ticker": "AAPL",
            "company_name": "Apple Inc"
        }
        ```
        
        Indian stocks:
        ```
        POST /score
        {
            "ticker": "TCS",
            "company_name": "Tata Consultancy Services",
            "ticker_suffix": ".NS"
        }
        ```
    """
    if finrag_system is None or ensemble_scorer is None:
        raise HTTPException(status_code=503, detail="Scoring system not initialized")
    
    try:
        company_name = request.company_name or request.ticker
        logger.info(f"Scoring request: {request.ticker}{request.ticker_suffix} ({company_name})")
        
        result = ensemble_scorer.score_company(
            finrag=finrag_system,
            ticker=request.ticker,
            company_name=company_name,
            ticker_suffix=request.ticker_suffix
        )
        
        # Determine recommendation
        if result.direction == "bullish" and result.confidence > 70:
            recommendation = "STRONG BUY"
        elif result.direction == "bullish":
            recommendation = "BUY"
        elif result.direction == "neutral" and result.score > 50:
            recommendation = "HOLD (Slight Positive)"
        elif result.direction == "neutral":
            recommendation = "HOLD"
        elif result.direction == "bearish" and result.confidence > 70:
            recommendation = "STRONG SELL"
        else:
            recommendation = "SELL"
        
        # Save output to JSON if requested
        if request.save_output:
            try:
                output_dir = Path("output")
                output_dir.mkdir(exist_ok=True)
                output_file = output_dir / f"{request.ticker}_score.json"
                
                with open(output_file, 'w') as f:
                    f.write(result.to_json())
                
                logger.info(f"Results saved to: {output_file}")
            except Exception as e:
                logger.warning(f"Failed to save output: {e}")
        
        return ScoreResponse(
            ticker=request.ticker,
            company_name=company_name,
            score=result.score,
            direction=result.direction,
            confidence=result.confidence,
            recommendation=recommendation,
            time_horizon=result.time_horizon,
            component_scores={
                "sentiment": result.sentiment_score,
                "yoy_trends": result.yoy_trend_score,
                "risk_adjusted": result.risk_adjusted_score,
                "quantitative": result.quantitative_score,
                "llm_judge": result.llm_judge_score
            },
            breakdown=result.breakdown,
            success=True
        )
        
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")


@app.get("/query", response_model=QueryResponse)
async def query_system_get(
    question: str = Query(..., description="Question to ask"),
    retrieval_method: str = Query("collapsed_tree", description="Retrieval method"),
    top_k: int = Query(10, ge=1, le=50, description="Number of documents to retrieve")
):
    """
    Query endpoint with GET method (alternative to POST).
    
    Example:
        GET /query?question=What%20is%20Apple%27s%20revenue&top_k=10
    """
    request = QueryRequest(
        question=question,
        retrieval_method=retrieval_method,
        top_k=top_k
    )
    return await query_system(request)


@app.get("/score", response_model=ScoreResponse)
async def score_stock_get(
    ticker: str = Query(..., description="Stock ticker symbol"),
    company_name: Optional[str] = Query(None, description="Company name"),
    ticker_suffix: str = Query("", description="Ticker suffix"),
    save_output: bool = Query(True, description="Save score to JSON file")
):
    """
    Score endpoint with GET method (alternative to POST).
    
    Example:
        GET /score?ticker=AAPL&company_name=Apple
        GET /score?ticker=TCS&ticker_suffix=.NS&save_output=true
    """
    request = ScoreRequest(
        ticker=ticker,
        company_name=company_name,
        ticker_suffix=ticker_suffix,
        save_output=save_output
    )
    return await score_stock(request)


def main():
    """Run the API server."""
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main()
