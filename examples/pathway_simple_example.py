"""
Simple example: Using PathwayVectorStore directly with pre-computed embeddings.
This example doesn't require a pre-built tree and demonstrates core functionality.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from finrag.vectorstore import PathwayVectorStore, PathwayConfig
from finrag.core.clustering import ClusterNode


def main():
    """Demonstrate PathwayVectorStore with pre-computed embeddings."""
    
    print("="*80)
    print("PathwayVectorStore - Simple Example")
    print("Using Pre-computed Embeddings")
    print("="*80)
    print()
    
    # ========================================
    # STEP 1: Create Configuration
    # ========================================
    print("📋 Step 1: Creating VectorStore configuration...")
    
    config = PathwayConfig(
        dimension=384,  # Example: sentence-transformers dimension
        metric="cosine",  # cosine similarity
        index_type="usearch"  # Fast approximate search
    )
    
    print(f"   ✓ Dimension: {config.dimension}")
    print(f"   ✓ Metric: {config.metric}")
    print(f"   ✓ Index Type: {config.index_type}")
    
    # ========================================
    # STEP 2: Initialize VectorStore
    # ========================================
    print("\n🔧 Step 2: Initializing VectorStore...")
    
    store = PathwayVectorStore(config)
    
    stats = store.get_statistics()
    print(f"   ✓ Backend: {stats['backend']}")
    print(f"   ✓ Ready to accept nodes")
    
    # ========================================
    # STEP 3: Create Sample Documents with Embeddings
    # ========================================
    print("\n📄 Step 3: Creating sample documents...")
    
    # Sample financial documents
    documents = [
        {
            "id": "doc_1",
            "text": "Apple Inc. reported strong Q4 2024 earnings with revenue of $394.3 billion.",
            "metadata": {"company": "Apple", "year": 2024, "sector": "technology"}
        },
        {
            "id": "doc_2",
            "text": "Microsoft Azure cloud services grew 30% year-over-year in fiscal 2024.",
            "metadata": {"company": "Microsoft", "year": 2024, "sector": "technology"}
        },
        {
            "id": "doc_3",
            "text": "Tesla delivered 1.8 million vehicles in 2024, beating analyst expectations.",
            "metadata": {"company": "Tesla", "year": 2024, "sector": "automotive"}
        },
        {
            "id": "doc_4",
            "text": "JPMorgan Chase reported record profits driven by strong investment banking.",
            "metadata": {"company": "JPMorgan", "year": 2024, "sector": "finance"}
        },
        {
            "id": "doc_5",
            "text": "Amazon Web Services continues to dominate cloud infrastructure market.",
            "metadata": {"company": "Amazon", "year": 2024, "sector": "technology"}
        }
    ]
    
    # Create nodes with pre-computed embeddings
    # In real usage, you'd use your actual embedding model here
    nodes = []
    for doc in documents:
        # Simulate embedding (in practice, use your embedding model)
        embedding = np.random.rand(config.dimension)
        embedding = embedding / np.linalg.norm(embedding)  # Normalize
        
        node = ClusterNode(
            node_id=doc["id"],
            text=doc["text"],
            embedding=embedding,
            children=[],  # Leaf node (actual document)
            level=0,
            metadata=doc["metadata"]
        )
        nodes.append(node)
    
    print(f"   ✓ Created {len(nodes)} document nodes")
    
    # ========================================
    # STEP 4: Add Nodes and Build Index
    # ========================================
    print("\n🔨 Step 4: Building vector index...")
    
    store.add_nodes(nodes)
    store.build_index()
    
    stats = store.get_statistics()
    print(f"   ✓ Total nodes indexed: {stats['total_nodes']}")
    print(f"   ✓ Index built successfully")
    
    # ========================================
    # STEP 5: Search with Query Embedding
    # ========================================
    print("\n🔍 Step 5: Searching for similar documents...")
    
    # Simulate query embedding (in practice, embed your query text)
    query_text = "cloud computing revenue growth"
    query_embedding = np.random.rand(config.dimension)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    print(f"   Query: '{query_text}'")
    print(f"   Searching for top 3 results...")
    
    results = store.search(query_embedding, k=3)
    
    print(f"\n   Results:")
    for idx, (node, score) in enumerate(results, 1):
        print(f"\n   {idx}. {node.node_id} (Score: {score:.4f})")
        print(f"      Text: {node.text}")
        print(f"      Company: {node.metadata.get('company', 'N/A')}")
        print(f"      Sector: {node.metadata.get('sector', 'N/A')}")
    
    # ========================================
    # STEP 6: Filtered Search by Metadata
    # ========================================
    print("\n🎯 Step 6: Filtered search by metadata...")
    
    # Filter by sector
    print(f"   Filtering by sector='technology'")
    
    tech_results = store.search(
        query_embedding,
        k=5,
        filter_metadata={"sector": "technology"}
    )
    
    print(f"\n   Found {len(tech_results)} technology companies:")
    for node, score in tech_results:
        print(f"   - {node.metadata['company']}: {node.text[:60]}...")
    
    # ========================================
    # STEP 7: Metadata-Only Search
    # ========================================
    print("\n📊 Step 7: Metadata-only search (no embedding)...")
    
    # Find all documents from a specific company
    apple_docs = store.search_by_metadata({"company": "Apple"})
    
    print(f"   Found {len(apple_docs)} Apple documents:")
    for node in apple_docs:
        print(f"   - {node.node_id}: {node.text}")
    
    # ========================================
    # STEP 8: Statistics
    # ========================================
    print("\n📈 Step 8: Final statistics...")
    
    final_stats = store.get_statistics()
    
    print(f"\n   VectorStore Statistics:")
    print(f"   - Total Nodes: {final_stats['total_nodes']}")
    print(f"   - Backend: {final_stats['backend']}")
    print(f"   - Metric: {final_stats['metric']}")
    print(f"   - Dimension: {final_stats['embedding_dimension']}")
    print(f"   - Index Built: {final_stats['is_built']}")
    
    # ========================================
    # Summary
    # ========================================
    print("\n" + "="*80)
    print("✅ Example Complete!")
    print("="*80)
    
    print("""
Key Takeaways:
• PathwayVectorStore works with YOUR pre-computed embeddings
• No re-computation needed - embeddings are cached
• Supports metadata filtering (sector, company, year, etc.)
• Efficient search with cosine/L2/inner product metrics
• Automatic fallback to NumPy if Pathway not available
• Works on both Windows (NumPy) and Linux/WSL (Pathway)

Usage Pattern:
1. Create embeddings with YOUR model (OpenAI, Cohere, local, etc.)
2. Create ClusterNodes with embeddings
3. Add nodes to PathwayVectorStore
4. Build index once
5. Search with query embeddings

Next Steps:
• Replace random embeddings with actual embedding model
• Integrate with your document processing pipeline
• Add more metadata fields for filtering
• Scale to thousands of documents
• Enable streaming mode for real-time updates (Linux only)
""")


if __name__ == "__main__":
    main()
