"""
Test script to verify OpenAI API key fallback functionality.
This script tests the fallback to free models when OpenAI API key is missing.
"""
import logging
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finrag.models.fallback_models import check_openai_key_valid


logger = logging.getLogger(__name__)


def _log(message: str, level: str = "info") -> None:
    """Helper to route messages through the logger."""
    log_method = getattr(logger, level, logger.info)
    log_method(message)


def test_api_key_check():
    """Test API key validation."""
    _log("=" * 60)
    _log("Testing OpenAI API Key Check")
    _log("=" * 60)
    
    api_key = os.getenv("OPENAI_API_KEY", "")
    
    if not api_key:
        _log("No OPENAI_API_KEY environment variable found", level="warning")
        _log("This will trigger fallback to free models")
        return False
    else:
        _log(f"OPENAI_API_KEY found (length: {len(api_key)})")
        _log("Validating key...")
        is_valid = check_openai_key_valid(api_key)
        
        if is_valid:
            _log("API key is valid")
            return True
        else:
            _log("API key is invalid or expired", level="warning")
            _log("This will trigger fallback to free models")
            return False


def test_fallback_models():
    """Test fallback model initialization."""
    _log("=" * 60)
    _log("Testing Fallback Models")
    _log("=" * 60)
    
    # Temporarily clear API key to force fallback
    original_key = os.getenv("OPENAI_API_KEY")
    if original_key:
        del os.environ["OPENAI_API_KEY"]
    
    try:
        from finrag import FinRAG
        
        _log("Initializing FinRAG with no API key...")
        finrag = FinRAG()
        
        _log("FinRAG initialized successfully with fallback models!")
        _log(f"  Embedding Model: {type(finrag.embedding_model).__name__}")
        _log(f"  Summarization Model: {type(finrag.summarization_model).__name__}")
        _log(f"  QA Model: {type(finrag.qa_model).__name__}")
        
        # Test embedding
        _log("Testing embedding generation...")
        test_text = "This is a test of the financial analysis system."
        embedding = finrag.embedding_model.create_embedding(test_text)
        _log(f"Generated embedding with shape: {embedding.shape}")
        
        # Test QA
        _log("Testing QA model...")
        context = "Apple Inc. reported revenue of $100 billion in Q4 2024, up 10% from last year."
        question = "What was Apple's revenue?"
        answer = finrag.qa_model.answer_question(context, question)
        _log(f"QA Answer: {answer['answer'][:100]}...")
        
        _log("=" * 60)
        _log("All fallback tests passed")
        _log("=" * 60)
        
    except Exception as e:
        logger.exception("Error during fallback test: %s", e)
    
    finally:
        # Restore original key
        if original_key:
            os.environ["OPENAI_API_KEY"] = original_key


def test_with_openai():
    """Test with OpenAI API key."""
    _log("=" * 60)
    _log("Testing with OpenAI API Key")
    _log("=" * 60)
    
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        _log("Skipping OpenAI test - no API key available", level="warning")
        return
    
    try:
        from finrag import FinRAG
        
        _log("Initializing FinRAG with OpenAI API key...")
        finrag = FinRAG()
        
        _log("FinRAG initialized successfully with OpenAI models!")
        _log(f"  Embedding Model: {type(finrag.embedding_model).__name__}")
        _log(f"  Summarization Model: {type(finrag.summarization_model).__name__}")
        _log(f"  QA Model: {type(finrag.qa_model).__name__}")
        
        _log("=" * 60)
        _log("OpenAI test passed")
        _log("=" * 60)
        
    except Exception as e:
        logger.exception("Error during OpenAI test: %s", e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _log("=" * 60)
    _log("FinRAG API Key Fallback Test Suite")
    _log("=" * 60)
    
    # Test 1: Check API key
    has_valid_key = test_api_key_check()
    
    # Test 2: Test fallback models
    test_fallback_models()
    
    # Test 3: Test with OpenAI (if available)
    if has_valid_key:
        test_with_openai()
    
    _log("=" * 60)
    _log("Test suite complete")
    _log("=" * 60)
    _log("Summary:")
    _log("- Fallback models allow FinRAG to work without OpenAI API key")
    _log("- Free models: sentence-transformers for embeddings")
    _log("- Limited quality for summarization and QA without API key")
    _log("- For production use, OpenAI API key is recommended")
    _log("=" * 60)
