"""
Enhanced retrieval mechanisms with Pathway vector store support.
"""
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .tree import RAPTORTree, ClusterNode
from .base_models import BaseEmbeddingModel
from ..vectorstore import PathwayVectorStore, PathwayConfig


class RAPTORRetriever:
    """
    Implements retrieval strategies for the RAPTOR tree.
    Now supports both in-memory numpy and Pathway vector store backends.
    """
    
    def __init__(
        self,
        tree: RAPTORTree,
        embedding_model: BaseEmbeddingModel,
        top_k: int = 10,
        use_pathway: bool = False,
        pathway_config: PathwayConfig = None
    ):
        self.tree = tree
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.use_pathway = use_pathway
        
        # Initialize vector store if using Pathway
        self.vector_store = None
        if use_pathway:
            self.vector_store = PathwayVectorStore(pathway_config or PathwayConfig())
            # Add all tree nodes to vector store
            if tree.all_nodes:
                self._initialize_vector_store()
    
    def _initialize_vector_store(self) -> None:
        """Initialize Pathway vector store with tree nodes."""
        nodes = list(self.tree.all_nodes.values())
        self.vector_store.add_nodes(nodes)
        self.vector_store.build_index()
    
    def tree_traversal_retrieval(
        self,
        query: str,
        k: int = None
    ) -> List[Tuple[ClusterNode, float]]:
        """
        Retrieve nodes using tree traversal method.
        At each level, select top-k most similar nodes and expand them.
        
        Args:
            query: Query text
            k: Number of nodes to retrieve (default: self.top_k)
        
        Returns:
            List of (node, similarity_score) tuples
        """
        if k is None:
            k = self.top_k
        
        # Create query embedding
        query_embedding = self.embedding_model.create_embedding(query)
        
        # Start from root nodes
        current_nodes = self.tree.root_nodes
        retrieved_nodes = []
        
        # Traverse down the tree
        while current_nodes:
            if self.use_pathway and self.vector_store:
                # Use Pathway vector store for similarity search
                # Filter to only current level nodes
                current_node_ids = {node.node_id for node in current_nodes}
                
                # Search in vector store
                all_results = self.vector_store.search(query_embedding, k=len(current_nodes))
                
                # Filter to current nodes only
                filtered_results = [
                    (node, score) for node, score in all_results 
                    if node.node_id in current_node_ids
                ]
                
                # Get top-k
                top_nodes = filtered_results[:k]
            else:
                # Original numpy-based approach
                node_embeddings = np.array([node.embedding for node in current_nodes])
                similarities = cosine_similarity([query_embedding], node_embeddings)[0]
                
                # Get top-k nodes at this level
                top_indices = np.argsort(similarities)[-k:][::-1]
                top_nodes = [(current_nodes[i], similarities[i]) for i in top_indices]
            
            # Add to retrieved nodes
            retrieved_nodes.extend(top_nodes)
            
            # Expand to children
            next_level_nodes = []
            for node, _ in top_nodes:
                next_level_nodes.extend(node.children)
            
            current_nodes = next_level_nodes
        
        # Sort by similarity and return top-k overall
        retrieved_nodes.sort(key=lambda x: x[1], reverse=True)
        return retrieved_nodes[:k]
    
    def collapsed_tree_retrieval(
        self,
        query: str,
        k: int = None
    ) -> List[Tuple[ClusterNode, float]]:
        """
        Retrieve nodes using collapsed tree method.
        Consider all nodes in the tree and return top-k most similar.
        
        Args:
            query: Query text
            k: Number of nodes to retrieve (default: self.top_k)
        
        Returns:
            List of (node, similarity_score) tuples
        """
        if k is None:
            k = self.top_k
        
        # Create query embedding
        query_embedding = self.embedding_model.create_embedding(query)
        
        if self.use_pathway and self.vector_store:
            # Use Pathway vector store for similarity search
            retrieved_nodes = self.vector_store.search(query_embedding, k=k)
        else:
            # Original numpy-based approach
            all_nodes = list(self.tree.all_nodes.values())
            node_embeddings = np.array([node.embedding for node in all_nodes])
            
            # Calculate similarities
            similarities = cosine_similarity([query_embedding], node_embeddings)[0]
            
            # Get top-k nodes
            top_indices = np.argsort(similarities)[-k:][::-1]
            retrieved_nodes = [(all_nodes[i], similarities[i]) for i in top_indices]
        
        return retrieved_nodes
    
    def metadata_filtered_retrieval(
        self,
        query: str,
        metadata_filters: Dict[str, Any],
        k: int = None
    ) -> List[Tuple[ClusterNode, float]]:
        """
        Retrieve nodes with metadata filtering.
        Useful for sector/company/year specific queries.
        
        Args:
            query: Query text
            metadata_filters: Dictionary of metadata filters (e.g., {"sector": "technology"})
            k: Number of nodes to retrieve
        
        Returns:
            List of (node, similarity_score) tuples
        """
        if k is None:
            k = self.top_k
        
        # Create query embedding
        query_embedding = self.embedding_model.create_embedding(query)
        
        if self.use_pathway and self.vector_store:
            # Use Pathway vector store with filters
            retrieved_nodes = self.vector_store.search(
                query_embedding,
                k=k,
                filter_metadata=metadata_filters
            )
        else:
            # Filter nodes by metadata
            filtered_nodes = []
            for node in self.tree.all_nodes.values():
                match = True
                for key, value in metadata_filters.items():
                    if node.metadata.get(key) != value:
                        match = False
                        break
                if match:
                    filtered_nodes.append(node)
            
            if not filtered_nodes:
                return []
            
            # Calculate similarities
            node_embeddings = np.array([node.embedding for node in filtered_nodes])
            similarities = cosine_similarity([query_embedding], node_embeddings)[0]
            
            # Get top-k
            top_k = min(k, len(filtered_nodes))
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            retrieved_nodes = [(filtered_nodes[i], similarities[i]) for i in top_indices]
        
        return retrieved_nodes
    
    def retrieve(
        self,
        query: str,
        method: str = "tree_traversal",
        k: int = None,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[ClusterNode, float]]:
        """
        Retrieve relevant nodes using specified method.
        
        Args:
            query: Query text
            method: Retrieval method ("tree_traversal", "collapsed_tree", or "metadata_filtered")
            k: Number of nodes to retrieve
            metadata_filters: Optional metadata filters for filtered retrieval
        
        Returns:
            List of (node, similarity_score) tuples
        """
        if method == "tree_traversal":
            return self.tree_traversal_retrieval(query, k)
        elif method == "collapsed_tree":
            return self.collapsed_tree_retrieval(query, k)
        elif method == "metadata_filtered":
            if not metadata_filters:
                raise ValueError("metadata_filters required for metadata_filtered method")
            return self.metadata_filtered_retrieval(query, metadata_filters, k)
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
    
    def retrieve_with_context(
        self,
        query: str,
        method: str = "tree_traversal",
        k: int = None,
        include_children: bool = True,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Retrieve relevant nodes and format as context string.
        
        Args:
            query: Query text
            method: Retrieval method
            k: Number of nodes to retrieve
            include_children: Whether to include children text
            metadata_filters: Optional metadata filters
        
        Returns:
            Formatted context string
        """
        retrieved_nodes = self.retrieve(query, method, k, metadata_filters)
        
        context_parts = []
        for idx, (node, score) in enumerate(retrieved_nodes):
            context_parts.append(f"[Document {idx+1}] (Relevance: {score:.3f})")
            context_parts.append(node.text)
            
            # Add children text if requested and node has children
            if include_children and node.children:
                for child_idx, child in enumerate(node.children[:3]):  # Limit to 3 children
                    context_parts.append(f"  [Sub-document {idx+1}.{child_idx+1}]")
                    context_parts.append(f"  {child.text}")
            
            context_parts.append("")  # Empty line between documents
        
        return "\n".join(context_parts)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get retrieval statistics."""
        stats = {
            "top_k": self.top_k,
            "use_pathway": self.use_pathway,
            "total_nodes": len(self.tree.all_nodes)
        }
        
        if self.use_pathway and self.vector_store:
            stats["vector_store"] = self.vector_store.get_statistics()
        
        return stats
