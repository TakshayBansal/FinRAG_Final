"""Main FinRAG implementation combining all components."""
from typing import List, Dict, Any, Optional
import logging
import numpy as np
from pathlib import Path
import PyPDF2
import warnings

from .config import FinRAGConfig
from .models import (
    OpenAIEmbeddingModel,
    OpenAISummarizationModel,
    OpenAIQAModel,
    FinancialChunker
)
from .models.fallback_models import (
    SentenceTransformerEmbeddingModel,
    FlanT5SummarizationModel,
    FlanT5QAModel,
    check_openai_key_valid
)
from .core.tree import RAPTORTree, TreeConfig
from .core.retrieval import RAPTORRetriever
from .core.retrieval_pathway import RAPTORRetriever as RAPTORRetrieverPathway
from .utils.filtered_parser import FilteredDocumentParser
from .vectorstore import PathwayVectorStore, PathwayConfig


logger = logging.getLogger(__name__)


class FinRAG:
    """
    Main FinRAG class implementing retrieval-augmented generation
    with RAPTOR-style hierarchical indexing for financial documents.
    """
    
    def __init__(self, config: FinRAGConfig = None, use_pathway: bool = False, pathway_config: PathwayConfig = None):
        """
        Initialize FinRAG system.
        
        Args:
            config: FinRAG configuration
            use_pathway: Whether to use Pathway vector store for embeddings (default: False)
            pathway_config: Pathway configuration (optional)
        """
        self.config = config or FinRAGConfig()
        self.use_pathway = use_pathway
        self.pathway_config = pathway_config
        
        # Check if OpenAI API key is available and valid
        has_openai = check_openai_key_valid(self.config.openai_api_key)
        
        if not has_openai:
            warnings.warn(
                "OpenAI API key was not provided. Falling back to open-source models. "
                "Set the OPENAI_API_KEY environment variable to enable OpenAI endpoints.",
                RuntimeWarning,
            )
        
        # Initialize models with fallback
        if has_openai:
            self.embedding_model = OpenAIEmbeddingModel(
                model=self.config.embedding_model,
                api_key=self.config.openai_api_key
            )
            
            self.summarization_model = OpenAISummarizationModel(
                model=self.config.summarization_model,
                api_key=self.config.openai_api_key
            )
            
            self.qa_model = OpenAIQAModel(
                model=self.config.llm_model,
                api_key=self.config.openai_api_key
            )
        else:
            # Use fallback models (free, open-source AI)
            self.embedding_model = SentenceTransformerEmbeddingModel(
                model="all-MiniLM-L6-v2"
            )
            
            self.summarization_model = FlanT5SummarizationModel(
                model_name="google/flan-t5-small"
            )
            
            self.qa_model = FlanT5QAModel(
                model_name="google/flan-t5-small"
            )
        
        self.chunker = FinancialChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        
        # Initialize tree
        tree_config = TreeConfig(
            max_depth=self.config.tree_depth,
            max_cluster_size=self.config.max_cluster_size,
            min_cluster_size=self.config.min_cluster_size,
            summarization_length=self.config.summarization_length
        )
        
        # Pass pathway_config to tree if using Pathway
        self.tree = RAPTORTree(
            embedding_model=self.embedding_model,
            summarization_model=self.summarization_model,
            config=tree_config,
            use_metadata_clustering=self.config.use_metadata_clustering,
            pathway_config=self.pathway_config if self.use_pathway else None
        )
        
        self.retriever = None
    
    def load_pdf(
        self, 
        pdf_path: str, 
        use_llamaparse: bool = None,
        use_filtering: bool = None,
        sections_to_extract: Optional[List[str]] = None
    ) -> str:
        """
        Load text from a PDF file using LlamaParse (preferred) or PyPDF2 (fallback).
        
        Args:
            pdf_path: Path to PDF file
            use_llamaparse: Override config to force LlamaParse usage (None = use config)
            use_filtering: Whether to use filtered parsing (None = use config)
            sections_to_extract: Specific sections to extract (None = all default sections)
        
        Returns:
            Extracted text (filtered if enabled, markdown/plain text otherwise)
        """
        # Determine which parser to use
        if use_llamaparse is None:
            use_llamaparse = self.config.use_llamaparse
        
        if use_filtering is None:
            use_filtering = getattr(self.config, 'use_filtered_parsing', False)
        
        # Try LlamaParse first if enabled and API key is available
        if use_llamaparse and self.config.llamaparse_api_key:
            try:
                from llama_cloud_services import LlamaParse
                
                # Use filtered parsing if enabled
                if use_filtering:
                    self._log("Using LlamaParse with intelligent filtering...")
                    
                    # Initialize filtered parser
                    filtered_parser = FilteredDocumentParser(
                        sections_to_extract=sections_to_extract
                    )
                    
                    # Generate system prompt for section extraction
                    system_prompt = filtered_parser.generate_system_prompt()
                    
                    # Parse with custom prompt
                    parser = LlamaParse(
                        api_key=self.config.llamaparse_api_key,
                        num_workers=10,
                        verbose=False,
                        target_pages = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50",
                        parse_mode="parse_document_with_llm",  # Use LLM mode for filtering
                        language=self.config.llamaparse_language,
                        system_prompt=system_prompt
                    )
                    
                    result = parser.parse(pdf_path)
                    raw_markdown = result.get_markdown()
                    
                    # Consolidate and filter sections
                    consolidated_data = filtered_parser.consolidate_sections(raw_markdown)
                    
                    # Get statistics
                    stats = filtered_parser.get_statistics(consolidated_data)
                    self._log(
                        "Filtered parsing complete: "
                        f"sections={stats['total_sections']}, items={stats['total_items']}, "
                        f"coverage={stats['coverage']:.1f}%"
                    )
                    
                    # Convert to text format for embedding
                    text = filtered_parser.convert_to_text(consolidated_data)
                    
                    # Optionally save outputs for debugging
                    if hasattr(self.config, 'save_filtered_outputs') and self.config.save_filtered_outputs:
                        output_dir = Path(pdf_path).parent / "filtered_outputs"
                        base_name = Path(pdf_path).stem
                        saved_files = filtered_parser.save_outputs(
                            consolidated_data, 
                            str(output_dir),
                            base_name
                        )
                        self._log(f"Filtered outputs saved to {output_dir}")
                    
                    self._log(
                        "Filtered text prepared: "
                        f"length={len(text)} characters (original {len(raw_markdown)})"
                    )
                    return text
                
                else:
                    # Standard LlamaParse without filtering
                    self._log("Using LlamaParse for document extraction...")
                    parser = LlamaParse(
                        api_key=self.config.llamaparse_api_key,
                        num_workers=self.config.llamaparse_num_workers,
                        verbose=False,
                        parse_mode=self.config.llamaparse_mode,
                        language=self.config.llamaparse_language
                    )
                    
                    result = parser.parse(pdf_path)
                    text = result.get_markdown()
                    self._log(f"Parsed with LlamaParse: {len(text)} characters")
                    return text
                
            except ImportError:
                logger.warning(
                    "LlamaParse is not installed. Install with 'pip install llama-parse llama-cloud-services'."
                )
            except Exception as e:
                logger.warning("LlamaParse failed with error: %s", str(e))
        
        # Fallback to PyPDF2
        self._log("Using PyPDF2 for text extraction...")
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            self._log(f"Parsed with PyPDF2: {len(text)} characters")
        except Exception as e:
            logger.error("PyPDF2 failed with error: %s", str(e))
            raise
        
        return text
    
    def load_text(self, text_path: str) -> str:
        """
        Load text from a text file.
        
        Args:
            text_path: Path to text file
        
        Returns:
            File content
        """
        with open(text_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def add_documents(self, documents: List[str]) -> None:
        """
        Add documents to the RAPTOR tree.
        
        Args:
            documents: List of document texts
        """
        self._log("Chunking documents...")
        all_chunks = []
        for doc in documents:
            # Use metadata extraction if metadata clustering is enabled
            if self.config.use_metadata_clustering:
                chunks = self.chunker.chunk_text_with_metadata(doc)
            else:
                chunks = self.chunker.chunk_text(doc)
            all_chunks.extend(chunks)
        
        self._log(f"Created {len(all_chunks)} chunks")
        
        self._log("Creating embeddings...")
        # Create embeddings in batches
        batch_size = 100
        embeddings_list = []
        
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            batch_texts = [chunk["text"] for chunk in batch]
            batch_embeddings = self.embedding_model.create_embeddings(batch_texts)
            embeddings_list.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings_list)
        self._log(f"Created {len(embeddings)} embeddings")
        
        self._log("Building RAPTOR tree...")
        self.tree.build_tree(all_chunks, embeddings)
        
        self._log("Initializing retriever...")
        if self.use_pathway:
            self.retriever = RAPTORRetrieverPathway(
                tree=self.tree,
                embedding_model=self.embedding_model,
                top_k=self.config.top_k,
                use_pathway=True,
                pathway_config=self.pathway_config
            )
            self._log("Using Pathway vector store for retrieval")
        else:
            self.retriever = RAPTORRetriever(
                tree=self.tree,
                embedding_model=self.embedding_model,
                top_k=self.config.top_k
            )
        
        self._log("FinRAG system is ready.")
    
    def add_documents_incremental(self, documents: List[str]) -> None:
        """
        Incrementally add new documents to an existing RAPTOR tree.
        
        This updates the tree structure and all parent layers without rebuilding from scratch.
        The retriever is automatically updated to use the new tree.
        
        Args:
            documents: List of new document texts to add
        
        Raises:
            RuntimeError: If no tree exists yet (call add_documents first)
        """
        if not self.tree.all_nodes:
            raise RuntimeError(
                "No existing tree found. Use add_documents() to build the initial tree first."
            )
        
        self._log("Processing new documents for incremental addition...")
        
        # Chunk new documents
        self._log("Chunking new documents...")
        all_chunks = []
        for doc in documents:
            # Use metadata extraction if metadata clustering is enabled
            if self.config.use_metadata_clustering:
                chunks = self.chunker.chunk_text_with_metadata(doc)
            else:
                chunks = self.chunker.chunk_text(doc)
            all_chunks.extend(chunks)
        
        self._log(f"Created {len(all_chunks)} new chunks")
        
        # Create embeddings for new chunks
        self._log("Creating embeddings for new chunks...")
        batch_size = 100
        embeddings_list = []
        
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            batch_texts = [chunk["text"] for chunk in batch]
            batch_embeddings = self.embedding_model.create_embeddings(batch_texts)
            embeddings_list.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings_list)
        self._log(f"Created {len(embeddings)} embeddings")
        
        # Add to tree incrementally
        self._log("Updating RAPTOR tree incrementally...")
        self.tree.add_documents_incremental(all_chunks, embeddings)
        
        # Retriever automatically uses updated tree (no reinit needed)
        self._log("Tree updated successfully. Retriever is using updated tree.")
    
    def query(
        self,
        question: str,
        retrieval_method: str = None,
        top_k: int = None
    ) -> Dict[str, Any]:
        """
        Query the FinRAG system.
        
        Args:
            question: Question to answer
            retrieval_method: Retrieval method to use
            top_k: Number of documents to retrieve
        
        Returns:
            Dictionary containing answer and metadata
        """
        if self.retriever is None:
            raise RuntimeError("No documents added. Call add_documents() first.")
        
        if retrieval_method is None:
            retrieval_method = self.config.traversal_method
        
        if top_k is None:
            top_k = self.config.top_k
        
        # Retrieve relevant context
        self._log(f"Retrieving context using {retrieval_method}...")
        self._log(f"Retriever type: {type(self.retriever).__name__}")
        if hasattr(self.retriever, 'use_pathway'):
            self._log(f"Using Pathway: {self.retriever.use_pathway}")
        if hasattr(self.retriever, 'vector_store'):
            self._log(f"Vector store available: {self.retriever.vector_store is not None}")
        
        context = self.retriever.retrieve_with_context(
            question,
            method=retrieval_method,
            k=top_k,
            include_children=True  # Include children context for richer information
        )
        
        # Retrieve nodes for metadata
        retrieved_nodes = self.retriever.retrieve(question, retrieval_method, top_k)
        
        # Answer question
        self._log("Generating answer...")
        result = self.qa_model.answer_question(context, question)
        result["retrieved_nodes"] = [
            {
                "node_id": node.node_id,
                "level": node.level,
                "score": float(score),
                "text_preview": node.text[:200] + "..." if len(node.text) > 200 else node.text
            }
            for node, score in retrieved_nodes
        ]
        result["retrieval_method"] = retrieval_method
        
        return result
    
    def save(self, path: str) -> None:
        """
        Save the FinRAG system to disk.
        
        Args:
            path: Directory path to save to
        """
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save tree
        self.tree.save(path)
        
        self._log(f"FinRAG state saved to {path}.")
    
    def load(self, path: str) -> None:
        """
        Load a saved FinRAG system from disk.
        
        Args:
            path: Directory path to load from
        """
        # Load tree with pathway_config if using Pathway
        self.tree = RAPTORTree.load(
            path,
            self.embedding_model,
            self.summarization_model,
            pathway_config=self.pathway_config if self.use_pathway else None
        )
        
        # Initialize retriever
        if self.use_pathway:
            self.retriever = RAPTORRetrieverPathway(
                tree=self.tree,
                embedding_model=self.embedding_model,
                top_k=self.config.top_k,
                use_pathway=True,
                pathway_config=self.pathway_config
            )
            self._log("Loaded with Pathway vector store")
        else:
            self.retriever = RAPTORRetriever(
                tree=self.tree,
                embedding_model=self.embedding_model,
                top_k=self.config.top_k
            )
        
        self._log(f"FinRAG state loaded from {path}.")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the current tree.
        
        Returns:
            Dictionary of statistics
        """
        if not self.tree.all_nodes:
            return {"message": "No documents added yet"}
        
        levels = {}
        for node in self.tree.all_nodes.values():
            levels[node.level] = levels.get(node.level, 0) + 1
        
        return {
            "total_nodes": len(self.tree.all_nodes),
            "leaf_nodes": len(self.tree.leaf_nodes),
            "root_nodes": len(self.tree.root_nodes),
            "levels": levels,
            "tree_depth": max(levels.keys()) if levels else 0
        }

    def _log(self, message: str, level: int = logging.INFO) -> None:
        """Log helper that respects the verbose flag while surfacing warnings."""
        if level >= logging.WARNING or self.config.verbose:
            logger.log(level, message)
