"""
Test script to verify FinRAG installation and basic functionality.
Run this after installation to ensure everything is working.
"""
import logging
import os
import sys


logger = logging.getLogger(__name__)

def test_imports():
    """Test that all required packages are installed."""
    logger.info("Testing imports...")
    
    required_packages = [
        ("openai", "OpenAI"),
        ("numpy", "NumPy"),
        ("sklearn", "scikit-learn"),
        ("umap", "umap-learn"),
        ("tiktoken", "tiktoken"),
        ("PyPDF2", "PyPDF2"),
        ("pandas", "pandas"),
    ]
    
    optional_packages = [
        ("llama_cloud_services", "LlamaParse (recommended for PDF parsing)"),
    ]
    
    failed = []
    for package, name in required_packages:
        try:
            __import__(package)
            logger.info("  - %s", name)
        except ImportError:
            logger.error("  - %s not found", name)
            failed.append(name)
    
    if failed:
        logger.error("Missing packages: %s", ", ".join(failed))
        logger.info("Run: pip install -r requirements.txt")
        return False
    
    logger.info("All required packages installed")
    logger.info("")
    
    # Check optional packages
    logger.info("Checking optional packages...")
    for package, name in optional_packages:
        try:
            __import__(package)
            logger.info("  - %s", name)
        except ImportError:
            logger.info("  - %s not found (optional)", name)
    
    logger.info("")
    return True


def test_api_key():
    """Test that API keys are set."""
    logger.info("Testing API keys...")
    
    # Check OpenAI API key (required)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not set (required)")
        logger.info("Set your OpenAI API key using:")
        logger.info("  Windows PowerShell: $env:OPENAI_API_KEY='your-key'")
        logger.info("  Linux/Mac: export OPENAI_API_KEY='your-key'")
        return False
    
    logger.info("  - OPENAI_API_KEY found (length: %s)", len(api_key))
    
    # Check LlamaParse API key (optional but recommended)
    llama_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if llama_key:
        logger.info("  - LLAMA_CLOUD_API_KEY found (length: %s)", len(llama_key))
    else:
        logger.info("  - LLAMA_CLOUD_API_KEY not set (optional but recommended)")
        logger.info("    LlamaParse provides better PDF parsing for financial docs")
        logger.info("    Get key at: https://cloud.llamaindex.ai/")
    
    logger.info("Required API keys configured")
    logger.info("")
    return True


def test_basic_functionality():
    """Test basic FinRAG functionality."""
    logger.info("Testing FinRAG components...")
    
    try:
        from config import FinRAGConfig
        logger.info("  - Config import")
        
        from base_models import BaseEmbeddingModel
        logger.info("  - Base models import")
        
        from models import OpenAIEmbeddingModel, FinancialChunker
        logger.info("  - Models import")
        
        from clustering import RAPTORClustering
        logger.info("  - Clustering import")
        
        from tree import RAPTORTree
        logger.info("  - Tree import")
        
        from retrieval import RAPTORRetriever
        logger.info("  - Retrieval import")
        
        from finrag import FinRAG
        logger.info("  - FinRAG import")
        
        logger.info("All components loaded")
        logger.info("")
        return True
        
    except Exception as e:
        logger.exception("Component loading failed: %s", e)
        return False


def test_config():
    """Test configuration."""
    logger.info("Testing configuration...")
    
    try:
        from config import FinRAGConfig
        
        # Test with environment variable
        config = FinRAGConfig()
        logger.info("  - Default config created")
        logger.info("    - Chunk size: %s", config.chunk_size)
        logger.info("    - Tree depth: %s", config.tree_depth)
        logger.info("    - Top-k: %s", config.top_k)

        logger.info("Configuration working")
        logger.info("")
        return True
        
    except Exception as e:
        logger.exception("Configuration failed: %s", e)
        return False


def test_chunker():
    """Test the chunker."""
    logger.info("Testing financial chunker...")
    
    try:
        from models import FinancialChunker
        
        chunker = FinancialChunker(chunk_size=100, chunk_overlap=10)
        
        sample_text = """
        Company XYZ reported revenue of $500M in Q4 2024, up 25% year-over-year.
        Net income was $125M, representing a 30% increase.
        The company's operating margin improved to 25%.
        """
        
        chunks = chunker.chunk_text(sample_text)
        logger.info("  - Created %s chunks", len(chunks))
        if chunks:
            logger.info("    - Sample chunk length: %s chars", len(chunks[0]["text"]))

        logger.info("Chunker working")
        logger.info("")
        return True
        
    except Exception as e:
        logger.exception("Chunker test failed: %s", e)
        return False


def run_all_tests():
    """Run all tests."""
    logger.info("%s", "=" * 60)
    logger.info("FinRAG Installation Test")
    logger.info("%s", "=" * 60)
    logger.info("")
    
    results = []
    
    # Test imports
    results.append(("Package imports", test_imports()))
    
    # Test API key
    results.append(("API key", test_api_key()))
    
    # Test components
    results.append(("Component loading", test_basic_functionality()))
    
    # Test config
    results.append(("Configuration", test_config()))
    
    # Test chunker
    results.append(("Chunker", test_chunker()))
    
    # Summary
    logger.info("%s", "=" * 60)
    logger.info("Test Summary")
    logger.info("%s", "=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "PASS" if result else "FAIL"
        logger.info("%s %s", f"{name:20s}", status)

    logger.info("")
    logger.info("Results: %s/%s tests passed", passed, total)
    
    if passed == total:
        logger.info("All tests passed. FinRAG is ready to use.")
        logger.info("Next steps:")
        logger.info("  1. Run: python example.py")
        logger.info("  2. Or: python cli.py")
        logger.info("  3. Or: python main.py")
    else:
        logger.warning("Some tests failed. Please review the log messages above.")

    return passed == total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("Test interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected error while running installation tests: %s", e)
        sys.exit(1)
