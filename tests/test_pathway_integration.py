"""
Test Pathway vector store integration.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from finrag.vectorstore import PathwayVectorStore, PathwayConfig
    from finrag.core.clustering import ClusterNode
    import numpy as np
    
    print("✓ Pathway imports successful")
    
    # Test PathwayConfig
    config = PathwayConfig(
        dimension=384,
        metric="cosine",
        index_type="flat"
    )
    print(f"✓ PathwayConfig created: {config.dimension}D, {config.metric} metric")
    
    # Test PathwayVectorStore creation
    try:
        store = PathwayVectorStore(config)
        print("✓ PathwayVectorStore created")
        
        # Create test nodes
        test_nodes = []
        for i in range(5):
            node = ClusterNode(
                node_id=f"test_node_{i}",
                text=f"This is test document {i} about financial data",
                embedding=np.random.rand(384),
                children=[],
                level=0,
                metadata={"sector": "technology", "company": f"Company_{i}", "year": "2024"}
            )
            test_nodes.append(node)
        
        print(f"✓ Created {len(test_nodes)} test nodes")
        
        # Add nodes to store
        store.add_nodes(test_nodes)
        print("✓ Nodes added to vector store")
        
        # Build index
        store.build_index()
        print("✓ Index built successfully")
        
        # Test search
        query_embedding = np.random.rand(384)
        results = store.search(query_embedding, k=3)
        print(f"✓ Search successful: found {len(results)} results")
        
        # Test metadata filtering
        filtered_results = store.search(
            query_embedding,
            k=3,
            filter_metadata={"sector": "technology"}
        )
        print(f"✓ Metadata filtering successful: found {len(filtered_results)} results")
        
        # Get statistics
        stats = store.get_statistics()
        print(f"✓ Statistics: {stats['total_nodes']} nodes, dimension {stats['embedding_dimension']}")
        
        # Test save/load
        save_path = Path(__file__).parent.parent / "test_pathway_store"
        store.save(str(save_path))
        print(f"✓ Vector store saved to {save_path}")
        
        loaded_store = PathwayVectorStore.load(str(save_path))
        print("✓ Vector store loaded successfully")
        
        # Verify loaded store
        loaded_stats = loaded_store.get_statistics()
        assert loaded_stats['total_nodes'] == stats['total_nodes']
        print("✓ Loaded store verified")
        
        # Cleanup
        import shutil
        if save_path.exists():
            shutil.rmtree(save_path)
        print("✓ Cleanup successful")
        
        print("\n" + "="*60)
        print("✅ ALL PATHWAY TESTS PASSED!")
        print("="*60)
        print("\nPathway vector store integration is working correctly.")
        print("You can now use Pathway in FinRAG by setting use_pathway=True")
        
    except ImportError as e:
        print(f"\n⚠ Pathway not installed: {e}")
        print("\nTo use Pathway vector store, install it:")
        print("  pip install pathway")
        print("\nPathway is optional. FinRAG works without it using NumPy.")
    
except Exception as e:
    print(f"\n❌ Error during testing: {e}")
    import traceback
    traceback.print_exc()
    print("\nPathway integration test failed.")
    sys.exit(1)
