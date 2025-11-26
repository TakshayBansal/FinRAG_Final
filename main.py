"""
FinRAG - Complete Financial RAG System with Pathway VectorStore

This is the main entry point demonstrating all core features:
1. Building a RAPTOR tree with Pathway VectorStore
2. Incrementally updating the tree with new documents
3. Querying the tree for information retrieval
4. Scoring stocks using the financial scoring pipeline

Usage:
    python main.py --mode [build|update|query|score|all]
    
Examples:
    # Build initial tree
    python main.py --mode build
    
    # Update existing tree
    python main.py --mode update
    
    # Query the tree
    python main.py --mode query --question "What is Apple's performance?"
    
    # Score a stock
    python main.py --mode score --ticker AAPL
    
    # Run full pipeline
    python main.py --mode all --ticker MSFT

Configuration:
    - Pathway VectorStore is used as PRIMARY storage for embeddings
    - JSON is used as backup/structure only
    - Metadata clustering enabled for hierarchical organization
    - Supports both OpenAI and open-source models
"""

import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any
import logging
import json
import hashlib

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


class FinRAGPipeline:
    """
    Complete FinRAG pipeline with Pathway VectorStore integration.
    
    This class manages the entire workflow:
    - Tree building with Pathway as primary storage
    - Incremental updates
    - Query processing
    - Stock scoring
    """
    
    def __init__(
        self,
        tree_path: str = "finrag_tree",
        data_dir: str = "new_data",
        use_openai: bool = True
        
    ):
        """
        Initialize the FinRAG pipeline.
        
        Args:
            tree_path: Path to save/load the tree
            data_dir: Directory containing PDF documents
            use_openai: Whether to use OpenAI models (if False, uses open-source)
        """
        self.tree_path = Path(tree_path)
        self.data_dir = Path("new_data")
        self.cache_dir = Path("cache") / "parsed_docs"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure FinRAG
        self.config = FinRAGConfig()
        self.config.use_metadata_clustering = True  # Enable hierarchical clustering
        self.config.verbose = True
        
        # Configure Pathway VectorStore as PRIMARY storage
        self.pathway_config = PathwayConfig(
            host="127.0.0.1",
            port=8754,
            dimension=1536 if use_openai else 384,  # OpenAI vs sentence-transformers
            metric="cosine",
            index_type="usearch",  # HNSW index for fast similarity search
            enable_streaming=False  # Static mode for simplicity
        )
        
        # Initialize FinRAG with Pathway VectorStore
        logger.info("Initializing FinRAG with Pathway VectorStore as primary storage")
        self.finrag = FinRAG(
            config=self.config,
            use_pathway=True,  # Enable Pathway VectorStore
            pathway_config=self.pathway_config
        )
        
        # Initialize scoring components (lazy loading - will init when needed)
        self.ensemble_scorer = None
        self.scoring_config = ScoringConfig()
    
    def build_tree(self, force_rebuild: bool = False) -> None:
        """
        Build the RAPTOR tree from all PDFs in data directory.
        
        Embeddings are stored in Pathway VectorStore (primary) and JSON (backup).
        
        Args:
            force_rebuild: If True, rebuilds even if tree exists
        """
        print("\n" + "=" * 80)
        print("BUILDING FINRAG TREE")
        print("=" * 80)
        
        # Check if tree already exists
        if self.tree_path.exists() and not force_rebuild:
            logger.info(f"Tree already exists at {self.tree_path}")
            logger.info("Use force_rebuild=True to rebuild")
            return
        
        # Get all PDFs
        pdf_files = list(self.data_dir.glob("*.pdf"))
        print(self.data_dir)
        if not pdf_files:
            logger.error(f"No PDF files found in {self.data_dir}")
            logger.error("Please add PDF files to the data folder")
            return
        
        logger.info(f"Found {len(pdf_files)} PDF files")
        for pdf in pdf_files:
            logger.info(f"  - {pdf.name}")
        
        # Process all PDFs with caching
        all_documents = []
        logger.info("\nProcessing PDFs...")
        
        for i, pdf_path in enumerate(pdf_files, 1):
            logger.info(f"[{i}/{len(pdf_files)}] Processing: {pdf_path.name}")
            try:
                # Try to load from cache first
                text = self._load_or_parse_pdf(str(pdf_path))
                all_documents.append(text)
                logger.info(f"  ✓ Loaded {len(text):,} characters")
            except Exception as e:
                logger.error(f"  ✗ Error: {e}")
                continue
        
        if not all_documents:
            logger.error("No documents were successfully processed!")
            return
        
        logger.info(f"\n✓ Successfully processed {len(all_documents)}/{len(pdf_files)} PDFs")
        
        # Build tree with Pathway VectorStore
        logger.info("\nBuilding RAPTOR tree with Pathway VectorStore...")
        logger.info("Primary storage: Pathway VectorStore (HNSW index)")
        logger.info("Backup storage: JSON (structure + embeddings)")
        
        self.finrag.add_documents(all_documents)
        
        # Get statistics
        stats = self.finrag.get_statistics()
        logger.info("\nTree Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        
        # Save tree (both Pathway and JSON)
        logger.info(f"\nSaving tree to: {self.tree_path}")
        self.finrag.save(str(self.tree_path))
        
        # Verify Pathway VectorStore is active
        has_vectorstore = self.finrag.tree.vectorstore is not None
        logger.info(f"\n✓ Tree built successfully!")
        logger.info(f"  - Total nodes: {stats.get('total_nodes', 0)}")
        logger.info(f"  - Pathway VectorStore: {'✓ Active' if has_vectorstore else '✗ Not configured'}")
        logger.info(f"  - JSON backup: ✓ Saved")
        
        print("\n" + "=" * 80)
        print("BUILD COMPLETE")
        print("=" * 80)
    
    def update_tree(self, new_data_dir: str = None) -> None:
        """
        Incrementally update the tree with new documents from a folder.
        
        This is much faster than rebuilding from scratch.
        
        Args:
            new_data_dir: Path to folder containing new PDF files (if None, uses default new_data folder)
        """
        print("\n" + "=" * 80)
        print("UPDATING FINRAG TREE INCREMENTALLY")
        print("=" * 80)
        
        # Load existing tree
        if not self.tree_path.exists():
            logger.error(f"No existing tree found at {self.tree_path}")
            logger.error("Run build_tree() first")
            return
        
        logger.info(f"Loading existing tree from {self.tree_path}")
        self.finrag.load(str(self.tree_path))
        
        # Get initial statistics
        initial_stats = self.finrag.get_statistics()
        logger.info("\nInitial Tree Statistics:")
        for key, value in initial_stats.items():
            logger.info(f"  {key}: {value}")
        
        # Get new PDFs from specified directory
        if new_data_dir is None:
            new_data_dir = "new_data"
        
        new_data_path = Path(new_data_dir)
        if not new_data_path.exists():
            logger.error(f"Directory not found: {new_data_dir}")
            logger.error("Please create the directory and add PDF files")
            return
        
        logger.info(f"\nScanning for PDFs in: {new_data_path}")
        pdf_files = list(new_data_path.glob("*.pdf"))
        
        if not pdf_files:
            logger.info(f"No PDF files found in {new_data_dir}")
            return
        
        logger.info(f"Found {len(pdf_files)} new PDF(s):")
        for pdf in pdf_files:
            logger.info(f"  - {pdf.name}")
        
        new_pdf_paths = [str(pdf) for pdf in pdf_files]
        
        logger.info(f"\nProcessing {len(new_pdf_paths)} new PDF(s)...")
        
        # Process new PDFs with caching
        new_documents = []
        for i, pdf_path in enumerate(new_pdf_paths, 1):
            logger.info(f"[{i}/{len(new_pdf_paths)}] Processing: {Path(pdf_path).name}")
            try:
                # Try to load from cache first
                text = self._load_or_parse_pdf(pdf_path)
                new_documents.append(text)
                logger.info(f"  ✓ Loaded {len(text):,} characters")
            except Exception as e:
                logger.error(f"  ✗ Error: {e}")
                continue
        
        if not new_documents:
            logger.error("No new documents were successfully processed!")
            return
        
        # Update tree incrementally
        logger.info(f"\n✓ Successfully processed {len(new_documents)} new document(s)")
        logger.info("\nUpdating tree incrementally...")
        logger.info("  - Adding new leaf nodes")
        logger.info("  - Rebuilding parent layers")
        logger.info("  - Updating Pathway VectorStore")
        
        self.finrag.add_documents_incremental(new_documents)
        
        # Get updated statistics
        updated_stats = self.finrag.get_statistics()
        logger.info("\nUpdated Tree Statistics:")
        for key, value in updated_stats.items():
            logger.info(f"  {key}: {value}")
        
        # Show changes
        logger.info("\nChanges:")
        logger.info(f"  Total nodes: {initial_stats['total_nodes']} → {updated_stats['total_nodes']} "
                   f"(+{updated_stats['total_nodes'] - initial_stats['total_nodes']})")
        logger.info(f"  Leaf nodes: {initial_stats['leaf_nodes']} → {updated_stats['leaf_nodes']} "
                   f"(+{updated_stats['leaf_nodes'] - initial_stats['leaf_nodes']})")
        
        # Save updated tree
        logger.info(f"\nSaving updated tree to: {self.tree_path}")
        self.finrag.save(str(self.tree_path))
        
        logger.info("\n✓ Tree updated successfully!")
        logger.info("  - Pathway VectorStore: ✓ Updated")
        logger.info("  - JSON backup: ✓ Updated")
        
        print("\n" + "=" * 80)
        print("UPDATE COMPLETE")
        print("=" * 80)
    
    def query(self, question: str, method: str = "collapsed_tree", top_k: int = 10) -> Dict[str, Any]:
        """
        Query the tree using Pathway VectorStore for similarity search.
        
        Args:
            question: Question to ask
            method: Retrieval method (tree_traversal, collapsed_tree, etc.)
            top_k: Number of results to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        print("\n" + "=" * 80)
        print(f"QUERYING FINRAG TREE using {method} method")
        print("=" * 80)
        
        # Load tree if not already loaded
        if not self.finrag.tree.all_nodes:
            if not self.tree_path.exists():
                logger.error(f"No tree found at {self.tree_path}")
                logger.error("Run build_tree() first")
                return {}
            
            logger.info(f"Loading tree from {self.tree_path}")
            self.finrag.load(str(self.tree_path))
        
        logger.info(f"\nQuestion: {question}")
        logger.info(f"Retrieval method: {method}")
        logger.info(f"Top-k: {top_k}")
        logger.info(f"Using Pathway VectorStore for similarity search")
        
        # Query the system
        result = self.finrag.query(
            question=question,
            retrieval_method=method,
            top_k=top_k
        )
        
        # Display results
        print("\n" + "-" * 80)
        print("ANSWER")
        print("-" * 80)
        print(result.get('answer', 'No answer generated'))
        
        # Show retrieved nodes
        if 'retrieved_nodes' in result:
            print("\n" + "-" * 80)
            print(f"RETRIEVED NODES ({len(result['retrieved_nodes'])})")
            print("-" * 80)
            for i, node in enumerate(result['retrieved_nodes'], 1):
                print(f"\n{i}. Node: {node['node_id']}")
                print(f"   Level: {node['level']}")
                print(f"   Score: {node['score']:.4f}")
                print(f"   Preview: {node['text_preview']}")
        
        print("\n" + "=" * 80)
        print("QUERY COMPLETE")
        print("=" * 80)
        
        return result
    
    def score_stock(
        self, 
        ticker: str, 
        company_name: str = None,
        ticker_suffix: str = "",
        save_output: bool = True
    ) -> Dict[str, Any]:
        """
        Score a stock using ensemble method (sentiment, trends, risk, quantitative, LLM).
        
        Args:
            ticker: Stock ticker symbol (e.g., "AAPL", "MSFT", "TCS")
            company_name: Company name for RAG queries (if None, uses ticker)
            ticker_suffix: Suffix for ticker (e.g., ".NS" for NSE, ".BO" for BSE)
            save_output: Whether to save the score to JSON
            
        Returns:
            Dictionary with comprehensive stock score
        """
        print("\n" + "=" * 80)
        print(f"SCORING STOCK: {ticker}{ticker_suffix}")
        print("=" * 80)
        
        # Load tree if not already loaded
        if not self.finrag.tree.all_nodes:
            if not self.tree_path.exists():
                logger.error(f"No tree found at {self.tree_path}")
                logger.error("Run build_tree() first")
                return {}
            
            logger.info(f"Loading tree from {self.tree_path}")
            self.finrag.load(str(self.tree_path))
        
        # Use ticker as company name if not provided
        if company_name is None:
            company_name = ticker
        
        logger.info(f"\nScoring {company_name} ({ticker}{ticker_suffix})...")
        logger.info("Using ensemble method with 5 components:")
        logger.info("  1. Sentiment Analysis (25%)")
        logger.info("  2. YoY Trends (20%)")
        logger.info("  3. Risk-Adjusted Score (20%)")
        logger.info("  4. Quantitative Metrics (20%)")
        logger.info("  5. LLM Judge (15%)")
        
        try:
            # Initialize ensemble scorer if not already done
            if self.ensemble_scorer is None:
                logger.info("Initializing ensemble scorer...")
                self.ensemble_scorer = EnsembleScorer(config=self.scoring_config)
            
            # Run ensemble scoring
            logger.info("\nRunning ensemble scoring (this may take 30-60 seconds)...")
            result = self.ensemble_scorer.score_company(
                finrag=self.finrag,
                ticker=ticker,
                company_name=company_name,
                ticker_suffix=ticker_suffix
            )
            
            logger.info("✓ Scoring complete!")
            
            # Display results
            print("\n" + "-" * 80)
            print("FINAL SCORE")
            print("-" * 80)
            print(f"Score: {result.score:.1f}/100")
            print(f"Direction: {result.direction.upper()}")
            print(f"Confidence: {result.confidence:.1f}%")
            print(f"Time Horizon: {result.time_horizon}")
            
            # Recommendation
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
            
            print(f"\nRecommendation: {recommendation}")
            
            # Component breakdown
            print("\n" + "-" * 80)
            print("COMPONENT SCORES")
            print("-" * 80)
            print(f"Sentiment Analysis:    {result.sentiment_score:.1f}/100 (25%)")
            print(f"YoY Trends:            {result.yoy_trend_score:.1f}/100 (20%)")
            print(f"Risk-Adjusted:         {result.risk_adjusted_score:.1f}/100 (20%)")
            print(f"Quantitative Metrics:  {result.quantitative_score:.1f}/100 (20%)")
            print(f"LLM Judge:             {result.llm_judge_score:.1f}/100 (15%)")
            
            # Quantitative breakdown
            print("\n" + "-" * 80)
            print("QUANTITATIVE BREAKDOWN")
            print("-" * 80)
            quant_breakdown = result.breakdown.get("quantitative", {}).get("breakdown", {})
            for category, score in quant_breakdown.items():
                print(f"{category.replace('_', ' ').title():.<30} {score:.1f}/100")
            
            # Save output
            if save_output:
                output_dir = Path("output")
                output_dir.mkdir(exist_ok=True)
                output_file = output_dir / f"{ticker}_score.json"
                
                with open(output_file, 'w') as f:
                    f.write(result.to_json())
                
                logger.info(f"\n✓ Results saved to: {output_file}")
            
            print("\n" + "=" * 80)
            print("SCORING COMPLETE")
            print("=" * 80)
            
            # Return as dictionary
            return {
                "ticker": ticker,
                "company_name": company_name,
                "score": result.score,
                "direction": result.direction,
                "confidence": result.confidence,
                "recommendation": recommendation,
                "component_scores": {
                    "sentiment": result.sentiment_score,
                    "yoy_trends": result.yoy_trend_score,
                    "risk_adjusted": result.risk_adjusted_score,
                    "quantitative": result.quantitative_score,
                    "llm_judge": result.llm_judge_score
                },
                "breakdown": result.breakdown
            }
            
        except Exception as e:
            logger.error(f"Error scoring {ticker}: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _get_pdf_hash(self, pdf_path: str) -> str:
        """Get hash of PDF file for caching."""
        with open(pdf_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def _get_cache_path(self, pdf_path: str) -> Path:
        """Get cache file path for a PDF."""
        pdf_hash = self._get_pdf_hash(pdf_path)
        pdf_name = Path(pdf_path).stem
        return self.cache_dir / f"{pdf_name}_{pdf_hash}.txt"
    
    def _load_or_parse_pdf(self, pdf_path: str) -> str:
        """Load parsed text from cache or parse the PDF."""
        cache_path = self._get_cache_path(pdf_path)
        
        # Try loading from cache
        if cache_path.exists():
            logger.info(f"  📦 Loading from cache...")
            with open(cache_path, 'r', encoding='utf-8') as f:
                return f.read()
        
        # Parse PDF
        logger.info(f"  🔄 Parsing PDF...")
        text = self.finrag.load_pdf(pdf_path)
        
        # Save to cache
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(text)
        logger.info(f"  💾 Cached for future use")
        
        return text
    
    def run_full_pipeline(
        self, 
        ticker: str = "AAPL",
        company_name: str = None,
        ticker_suffix: str = ""
    ) -> None:
        """
        Run the complete pipeline: build → query → score.
        
        Args:
            ticker: Stock ticker to score
            company_name: Company name (defaults to ticker)
            ticker_suffix: Ticker suffix for exchanges
        """
        print("\n" + "=" * 80)
        print("RUNNING FULL FINRAG PIPELINE")
        print("=" * 80)
        print(f"\nTarget: {ticker}{ticker_suffix}")
        print("Pipeline: Build Tree → Query System → Score Stock")
        print("=" * 80)
        
        if company_name is None:
            company_name = ticker
        
        # Step 1: Build tree
        self.build_tree()
        
        # Step 2: Sample queries
        questions = [
            f"What is the latest information about {company_name}?",
            f"What are the financial metrics for {company_name}?",
            f"What are the risks for {company_name}?"
        ]
        
        for question in questions:
            self.query(question)
        
        # Step 3: Score stock
        self.score_stock(ticker, company_name, ticker_suffix)
        
        print("\n" + "=" * 80)
        print("FULL PIPELINE COMPLETE")
        print("=" * 80)


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="FinRAG - Financial RAG System with Pathway VectorStore"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["build", "update", "query", "score", "all"],
        default="all",
        help="Operation mode"
    )
    
    parser.add_argument(
        "--tree-path",
        type=str,
        default="finrag_tree",
        help="Path to save/load the tree"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing PDF documents"
    )
    parser.add_argument(
        "--new-data-dir",
        type=str,
        default="new_data",
        help="Directory containing new PDF documents"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to query (for query mode)"
    )
    
    parser.add_argument(
        "--ticker",
        type=str,
        default="HEROMOTOCO",
        help="Stock ticker to score (for score mode)"
    )
    
    parser.add_argument(
        "--company-name",
        type=str,
        help="Company name for RAG queries (defaults to ticker)"
    )
    
    parser.add_argument(
        "--ticker-suffix",
        type=str,
        default=".NS",
        help="Ticker suffix (e.g., '.NS' for NSE, '.BO' for BSE)"
    )
    
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild even if tree exists",
        default=True
    )
    
    parser.add_argument(
        "--retrieval-method",
        type=str,
        default="collapsed_tree",
        help="Retrieval method for queries"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of results to retrieve"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = FinRAGPipeline(
        tree_path=args.tree_path,
        data_dir=args.data_dir
    )
    
    # Execute based on mode
    if args.mode == "build":
        pipeline.build_tree(force_rebuild=args.force_rebuild)
    
    elif args.mode == "update":
        pipeline.update_tree(new_data_dir=args.new_data_dir)
    
    elif args.mode == "query":
        if not args.question:
            print("Error: --question required for query mode")
            sys.exit(1)
        pipeline.query(
            args.question,
            method=args.retrieval_method,
            top_k=args.top_k
        )
    
    elif args.mode == "score":
        pipeline.score_stock(
            args.ticker,
            company_name=args.company_name,
            ticker_suffix=args.ticker_suffix
        )
    
    elif args.mode == "all":
        pipeline.run_full_pipeline(args.ticker)


if __name__ == "__main__":
    main()
