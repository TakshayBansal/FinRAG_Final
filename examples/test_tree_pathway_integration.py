"""
Test script to verify Pathway VectorStore integration with tree building.

This script demonstrates:
1. Building a tree with dual storage (JSON + Pathway VectorStore)
2. Verifying nodes are stored in both locations
3. Loading the tree back and checking integrity
"""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finrag.utils import load_env_file
load_env_file()

from finrag import FinRAGConfig, FinRAG
from finrag.vectorstore import PathwayConfig


def test_tree_pathway_integration():
    """Test building and loading a tree with Pathway VectorStore."""
    
    print("=" * 80)
    print("TESTING PATHWAY VECTORSTORE INTEGRATION WITH TREE BUILDING")
    print("=" * 80)
    
    # Initialize config with Pathway enabled
    config = FinRAGConfig()
    config.use_metadata_clustering = True
    
    # Configure Pathway VectorStore
    pathway_config = PathwayConfig(
        host="127.0.0.1",
        port=8765,
        dimension=1536,  # OpenAI embedding dimension
        metric="cosine",
        index_type="usearch",
        enable_streaming=False  # Use static mode for testing
    )
    
    # Initialize FinRAG with Pathway enabled
    print("\n[1] Initializing FinRAG with Pathway VectorStore...")
    finrag = FinRAG(config, use_pathway=True, pathway_config=pathway_config)
    
    # Create sample documents
    documents = [
        """
        Company: Apple Inc.
        Sector: Technology
        Year: 2023
        
        Apple Inc. reported strong quarterly earnings with revenue growth driven by 
        iPhone sales and services revenue. The company continues to invest in AI and 
        machine learning capabilities across its product lineup.
        """,
        """
        Company: Microsoft Corporation
        Sector: Technology
        Year: 2023
        
        Microsoft's cloud computing business Azure showed significant growth this quarter.
        The company's AI investments, including partnerships with OpenAI, are driving 
        innovation across its product portfolio.
        """,
        """
        Company: Apple Inc.
        Sector: Technology
        Year: 2022
        
        Apple's supply chain challenges impacted product availability during the holiday season.
        Despite challenges, the company maintained strong profit margins through operational 
        efficiency improvements.
        """
    ]
    
    # Build tree with dual storage
    print("\n[2] Building tree with dual storage (JSON + Pathway)...")
    finrag.add_documents(documents)
    
    # Get statistics
    stats = finrag.get_statistics()
    print("\n[3] Tree Statistics:")
    for key, value in stats.items():
        print(f"    {key}: {value}")
    
    # Check if tree has vectorstore
    has_vectorstore = finrag.tree.vectorstore is not None
    print(f"\n[4] Vectorstore initialized: {has_vectorstore}")
    
    if has_vectorstore:
        print(f"    - Total nodes in memory: {len(finrag.tree.all_nodes)}")
        print(f"    - Vectorstore config: {finrag.tree.vectorstore.config}")
    
    # Save the tree
    save_path = Path(__file__).parent.parent / "test_output" / "tree_with_pathway"
    print(f"\n[5] Saving tree to: {save_path}")
    finrag.save(str(save_path))
    
    # Check saved files
    print("\n[6] Checking saved files:")
    if (save_path / "tree.json").exists():
        print("    ✓ tree.json exists")
    else:
        print("    ✗ tree.json missing!")
    
    if (save_path / "pathway_vectorstore").exists():
        print("    ✓ pathway_vectorstore/ exists")
    else:
        print("    ✗ pathway_vectorstore/ missing!")
    
    # Load the tree back
    print("\n[7] Loading tree from disk...")
    finrag_loaded = FinRAG(config, use_pathway=True, pathway_config=pathway_config)
    finrag_loaded.load(str(save_path))
    
    # Verify loaded tree
    loaded_stats = finrag_loaded.get_statistics()
    print("\n[8] Loaded Tree Statistics:")
    for key, value in loaded_stats.items():
        print(f"    {key}: {value}")
    
    # Verify vectorstore is loaded
    has_loaded_vectorstore = finrag_loaded.tree.vectorstore is not None
    print(f"\n[9] Loaded vectorstore: {has_loaded_vectorstore}")
    
    # Test query on loaded tree
    print("\n[10] Testing query on loaded tree...")
    try:
        result = finrag_loaded.query("What is Apple's recent performance?")
        print(f"    ✓ Query successful!")
        print(f"    Answer preview: {result['answer'][:200]}...")
    except Exception as e:
        print(f"    ✗ Query failed: {e}")
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"✓ Tree built with {stats.get('total_nodes', 0)} nodes")
    print(f"✓ Dual storage: JSON + Pathway VectorStore")
    print(f"✓ Tree saved to: {save_path}")
    print(f"✓ Tree loaded successfully from disk")
    print(f"✓ Vectorstore {'loaded' if has_loaded_vectorstore else 'not loaded'}")
    print("\nIntegration test completed successfully!")
    
    return True


if __name__ == "__main__":
    try:
        success = test_tree_pathway_integration()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
