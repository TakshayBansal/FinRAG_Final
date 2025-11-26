"""
Main entry point for FinRAG system with example usage.
"""
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Load environment variables from .env file
from finrag.utils import load_env_file
load_env_file()

from finrag import FinRAGConfig, FinRAG


logger = logging.getLogger(__name__)


def _log(message: str, level: str = "info") -> None:
    """Helper to send messages to the configured logger."""
    log_method = getattr(logger, level, logger.info)
    log_method(message)


def main():
    """Main function demonstrating FinRAG usage."""
    
    # API keys are loaded from .env file automatically
    # Or you can override them here if needed
    
    # Initialize config (reads from environment variables and .env file)
    config = FinRAGConfig()
    
    # Or override specific values:
    # config = FinRAGConfig(
    #     openai_api_key="your-key",  # Override .env value
    #     chunk_size=1024,            # Override default
    # )
    
    # Initialize FinRAG
    _log("Initializing FinRAG system...")
    finrag = FinRAG(config)
    
    # Load pre-built tree (built from all PDFs in data folder)
    tree_path = Path(__file__).parent.parent / "finrag_tree"
    
    if tree_path.exists():
        _log(f"Loading pre-built tree from: {tree_path}")
        finrag.load(str(tree_path))
        
        # Print statistics
        stats = finrag.get_statistics()
        _log("Tree loaded successfully!")
        _log("Tree Statistics:")
        for key, value in stats.items():
            _log(f"  {key}: {value}")
        
        # Example queries
        questions = [
            "What is the name of the company and its sector name?"
        ]
        
        _log("=" * 80)
        _log("Querying the system")
        _log("=" * 80)
        
        for question in questions:
            _log(f"Question: {question}")
            _log("-" * 80)
            
            result = finrag.query(question)
            
            _log(f"Answer:\n{result['answer']}")
            _log(f"Retrieved {len(result['retrieved_nodes'])} relevant nodes")
            _log(f"Retrieval method: {result['retrieval_method']}")
            
            # Show top 3 retrieved nodes
            _log("Top retrieved nodes:")
            for i, node_info in enumerate(result['retrieved_nodes'][:3], 1):
                _log(
                    f"  {i}. Level {node_info['level']} "
                    f"(score: {node_info['score']:.3f})"
                )
                _log(f"     {node_info['text_preview']}")
        
    else:
        _log(f"Tree not found at: {tree_path}", level="warning")
        _log("Please build the tree first by running:")
        _log("  python scripts/build_tree.py")
        _log("This will process all PDFs in the data folder and create a reusable tree.")
        # print("\nExample usage without PDF:")
        # print("="*80)
        
        # # Example with text documents
        # sample_docs = [
        #     """
        #     Company XYZ Financial Report Q4 2024
            
        #     Revenue: $150M (up 25% YoY)
        #     Net Income: $45M (up 30% YoY)
        #     Operating Margin: 30%
            
        #     Key Highlights:
        #     - Strong growth in cloud services segment
        #     - Successful product launch in Asian markets
        #     - Improved operational efficiency
        #     """,
        #     """
        #     Risk Factors:
            
        #     1. Market Competition: Intense competition from established players
        #     2. Regulatory Changes: Potential new regulations in key markets
        #     3. Currency Fluctuations: Exposure to foreign exchange risk
        #     4. Technology Disruption: Rapid changes in technology landscape
        #     """,
        #     """
        #     Future Outlook:
            
        #     The company expects continued growth in 2025 with projected revenue
        #     of $180-200M. Key focus areas include:
        #     - Expansion into new geographic markets
        #     - Investment in R&D for next-generation products
        #     - Strategic acquisitions to enhance market position
        #     """
        # ]
        
        # print("Processing sample financial documents...")
        # finrag.add_documents(sample_docs)
        
        # stats = finrag.get_statistics()
        # print("\nTree Statistics:")
        # for key, value in stats.items():
        #     print(f"  {key}: {value}")
        
        # # Query the system
        # question = "What is the revenue and growth rate?"
        # print(f"\nQuestion: {question}")
        # result = finrag.query(question)
        # print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
