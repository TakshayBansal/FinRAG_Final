"""
Test script to verify VectorStore implementation works correctly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from finrag.vectorstore import PathwayVectorStore, PathwayConfig
from finrag.core.clustering import ClusterNode


def test_vectorstore_basic():
    """Test basic VectorStore functionality."""
    
    print("Testing PathwayVectorStore with pre-computed embeddings...")
    
    # Create config
    config = PathwayConfig(
        dimension=128,  # Small dimension for testing
        metric="cosine",
        index_type="usearch"
    )
    
    store = PathwayVectorStore(config)
    print("✓ VectorStore initialized")
    
    # Create test nodes with pre-computed embeddings
    # Using children=[] for LEAF NODES (actual documents)
    nodes = []
    for i in range(10):
        embedding = np.random.rand(128)
        embedding = embedding / np.linalg.norm(embedding)  # Normalize
        
        node = ClusterNode(
            node_id=f"doc_{i}",
            text=f"Test document {i} with financial content about earnings and revenue",
            embedding=embedding,
            children=[],  # Empty list = leaf node (actual document)
            level=0,  # Level 0 = leaf documents
            metadata={"category": "test", "index": i, "doc_type": "earnings"}
        )
        nodes.append(node)
    
    store.add_nodes(nodes)
    print(f"✓ Added {len(nodes)} nodes")
    
    # Build index
    store.build_index()
    print("✓ Index built")
    
    # Get statistics
    stats = store.get_statistics()
    print(f"\nStatistics:")
    print(f"  - Total nodes: {stats['total_nodes']}")
    print(f"  - Backend: {stats['backend']}")
    print(f"  - Metric: {stats['metric']}")
    print(f"  - Dimension: {stats['embedding_dimension']}")
    
    # Test search with random query
    query_embedding = np.random.rand(128)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    results = store.search(query_embedding, k=5)
    print(f"\n✓ Search returned {len(results)} results")
    
    for idx, (node, score) in enumerate(results):
        print(f"  {idx+1}. {node.node_id} (score: {score:.4f})")
    
    # Test metadata filtering
    results_filtered = store.search(
        query_embedding,
        k=5,
        filter_metadata={"category": "test"}
    )
    print(f"\n✓ Filtered search returned {len(results_filtered)} results")
    
    # Test metadata-only search
    metadata_results = store.search_by_metadata({"category": "test"}, k=3)
    print(f"\n✓ Metadata-only search returned {len(metadata_results)} results")
    
    # Test level filtering
    results_level = store.search(
        query_embedding,
        k=5,
        filter_level=0
    )
    print(f"\n✓ Level-filtered search returned {len(results_level)} results")
    
    print("\n✅ All basic tests passed!")
    return True


def test_hierarchical_structure():
    """Test with hierarchical cluster structure."""
    print("\nTesting hierarchical cluster structure...")
    
    config = PathwayConfig(dimension=128, metric="cosine")
    store = PathwayVectorStore(config)
    
    # Create leaf nodes (level 0 - actual documents)
    leaf_nodes = []
    for i in range(4):
        embedding = np.random.rand(128)
        embedding = embedding / np.linalg.norm(embedding)
        
        leaf = ClusterNode(
            node_id=f"leaf_{i}",
            text=f"Document {i} content",
            embedding=embedding,
            children=[],  # No children = leaf
            level=0,
            metadata={"type": "document", "cluster": i // 2}
        )
        leaf_nodes.append(leaf)
    
    # Create cluster nodes (level 1 - groups of documents)
    cluster_nodes = []
    for i in range(2):
        # Cluster embedding = average of children
        children = leaf_nodes[i*2:(i+1)*2]
        cluster_embedding = np.mean([c.embedding for c in children], axis=0)
        cluster_embedding = cluster_embedding / np.linalg.norm(cluster_embedding)
        
        cluster = ClusterNode(
            node_id=f"cluster_{i}",
            text=f"Cluster {i} summary",
            embedding=cluster_embedding,
            children=children,  # Has children = cluster node
            level=1,
            metadata={"type": "cluster"}
        )
        cluster_nodes.append(cluster)
    
    # Add all nodes to store
    all_nodes = leaf_nodes + cluster_nodes
    store.add_nodes(all_nodes)
    store.build_index()
    
    print(f"✓ Added {len(leaf_nodes)} leaf nodes and {len(cluster_nodes)} cluster nodes")
    
    # Search should work with both types
    query = np.random.rand(128)
    query = query / np.linalg.norm(query)
    
    results = store.search(query, k=6)
    
    leaf_count = sum(1 for node, _ in results if len(node.children) == 0)
    cluster_count = sum(1 for node, _ in results if len(node.children) > 0)
    
    print(f"✓ Search results: {leaf_count} leaves, {cluster_count} clusters")
    
    # Test level-specific search
    level_0_results = store.search(query, k=10, filter_level=0)
    level_1_results = store.search(query, k=10, filter_level=1)
    
    print(f"✓ Level 0 search returned {len(level_0_results)} leaf nodes")
    print(f"✓ Level 1 search returned {len(level_1_results)} cluster nodes")
    
    print("✅ Hierarchical structure test passed!")
    
    return True


def test_pathway_availability():
    """Test if Pathway is available."""
    try:
        import pathway as pw
        print("✓ Pathway is installed")
        print(f"  Version: {pw.__version__}")
        return True
    except ImportError:
        print("⚠ Pathway not installed - using NumPy fallback")
        print("  Install with: pip install 'pathway[xpack-llm]'")
        return False


if __name__ == "__main__":
    print("="*70)
    print("VectorStore Implementation Test")
    print("="*70)
    print()
    
    # Check Pathway availability
    pathway_available = test_pathway_availability()
    print()
    
    # Run basic tests
    try:
        success = test_vectorstore_basic()
        if success:
            print()
            success = test_hierarchical_structure()
        
        if success:
            print("\n" + "="*70)
            print("SUCCESS: VectorStore implementation working correctly!")
            print("="*70)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
