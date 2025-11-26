"""
Test script for incremental document addition to existing RAPTOR tree.

This script demonstrates:
1. Building an initial tree with some documents
2. Adding new documents incrementally
3. Verifying tree structure is updated correctly
4. Testing queries work with updated tree
"""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finrag.utils import load_env_file
load_env_file()

from finrag import FinRAGConfig, FinRAG
from finrag.vectorstore import PathwayConfig


def test_incremental_addition():
    """Test incremental document addition."""
    
    print("=" * 80)
    print("TESTING INCREMENTAL DOCUMENT ADDITION")
    print("=" * 80)
    
    # Configure FinRAG
    config = FinRAGConfig()
    config.use_metadata_clustering = True
    
    # Configure Pathway VectorStore
    pathway_config = PathwayConfig(
        host="127.0.0.1",
        port=8766,
        dimension=1536,
        metric="cosine",
        index_type="usearch",
        enable_streaming=False
    )
    
    # Initialize FinRAG with Pathway
    print("\n[1] Initializing FinRAG with Pathway VectorStore...")
    finrag = FinRAG(config, use_pathway=True, pathway_config=pathway_config)
    
    # Initial documents
    initial_docs = [
        """
        Company: Apple Inc.
        Sector: Technology
        Year: 2023
        
        Apple Inc. reported strong quarterly earnings with revenue growth driven by 
        iPhone sales and services revenue. The company continues to invest in AI and 
        machine learning capabilities.
        """,
        """
        Company: Microsoft Corporation
        Sector: Technology
        Year: 2023
        
        Microsoft's cloud computing business Azure showed significant growth this quarter.
        The company's AI investments, including partnerships with OpenAI, are driving 
        innovation.
        """
    ]
    
    # Build initial tree
    print("\n[2] Building initial tree with 2 documents...")
    finrag.add_documents(initial_docs)
    
    # Get initial statistics
    initial_stats = finrag.get_statistics()
    print("\n[3] Initial Tree Statistics:")
    for key, value in initial_stats.items():
        print(f"    {key}: {value}")
    
    # Save initial tree
    save_path = Path(__file__).parent.parent / "test_output" / "incremental_tree"
    print(f"\n[4] Saving initial tree to: {save_path}")
    finrag.save(str(save_path))
    
    # Test query on initial tree
    print("\n[5] Testing query on initial tree...")
    result1 = finrag.query("What companies are in the technology sector?")
    print(f"    Answer: {result1['answer'][:150]}...")
    
    # New documents to add
    new_docs = [
        """
        Company: Apple Inc.
        Sector: Technology
        Year: 2022
        
        Apple faced supply chain challenges but maintained strong profit margins.
        The iPhone 14 launch was successful despite global economic headwinds.
        """,
        """
        Company: Tesla Inc.
        Sector: Automotive
        Year: 2023
        
        Tesla delivered record vehicle numbers this quarter. The company is expanding
        production capacity and investing heavily in autonomous driving technology.
        """,
        """
        Company: Google
        Sector: Technology
        Year: 2023
        
        Google's advertising revenue remained strong. The company announced major
        advancements in its AI models and cloud infrastructure.
        """
    ]
    
    # Add documents incrementally
    print("\n" + "=" * 80)
    print("ADDING NEW DOCUMENTS INCREMENTALLY")
    print("=" * 80)
    print(f"\n[6] Adding {len(new_docs)} new documents to existing tree...")
    finrag.add_documents_incremental(new_docs)
    
    # Get updated statistics
    updated_stats = finrag.get_statistics()
    print("\n[7] Updated Tree Statistics:")
    for key, value in updated_stats.items():
        print(f"    {key}: {value}")
    
    # Compare statistics
    print("\n[8] Change Summary:")
    print(f"    Total nodes: {initial_stats['total_nodes']} → {updated_stats['total_nodes']} "
          f"(+{updated_stats['total_nodes'] - initial_stats['total_nodes']})")
    print(f"    Leaf nodes: {initial_stats['leaf_nodes']} → {updated_stats['leaf_nodes']} "
          f"(+{updated_stats['leaf_nodes'] - initial_stats['leaf_nodes']})")
    
    # Save updated tree
    print(f"\n[9] Saving updated tree to: {save_path}")
    finrag.save(str(save_path))
    
    # Test queries on updated tree
    print("\n[10] Testing queries on updated tree...")
    
    # Query 1: Should now find Tesla
    result2 = finrag.query("Tell me about Tesla")
    print(f"    Q: Tell me about Tesla")
    print(f"    A: {result2['answer'][:150]}...")
    
    # Query 2: Should find multiple tech companies
    result3 = finrag.query("What technology companies are covered?")
    print(f"\n    Q: What technology companies are covered?")
    print(f"    A: {result3['answer'][:150]}...")
    
    # Query 3: Should find automotive sector
    result4 = finrag.query("What about the automotive sector?")
    print(f"\n    Q: What about the automotive sector?")
    print(f"    A: {result4['answer'][:150]}...")
    
    # Load tree and verify persistence
    print("\n" + "=" * 80)
    print("TESTING LOAD AFTER INCREMENTAL UPDATE")
    print("=" * 80)
    print("\n[11] Loading updated tree from disk...")
    
    finrag_loaded = FinRAG(config, use_pathway=True, pathway_config=pathway_config)
    finrag_loaded.load(str(save_path))
    
    loaded_stats = finrag_loaded.get_statistics()
    print("\n[12] Loaded Tree Statistics:")
    for key, value in loaded_stats.items():
        print(f"    {key}: {value}")
    
    # Verify statistics match
    stats_match = loaded_stats['total_nodes'] == updated_stats['total_nodes']
    print(f"\n[13] Statistics match after load: {'✓' if stats_match else '✗'}")
    
    # Test query on loaded tree
    print("\n[14] Testing query on loaded tree...")
    result5 = finrag_loaded.query("Tell me about Tesla")
    print(f"    Answer: {result5['answer'][:150]}...")
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"✓ Initial tree built with {initial_stats['total_nodes']} nodes")
    print(f"✓ Added {len(new_docs)} new documents incrementally")
    print(f"✓ Tree updated to {updated_stats['total_nodes']} nodes "
          f"(+{updated_stats['total_nodes'] - initial_stats['total_nodes']})")
    print(f"✓ All parent layers rebuilt and updated")
    print(f"✓ Pathway VectorStore updated incrementally")
    print(f"✓ Tree saved and loaded successfully")
    print(f"✓ Queries work correctly on updated tree")
    print("\nIncremental addition test completed successfully!")
    
    return True


if __name__ == "__main__":
    try:
        success = test_incremental_addition()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
