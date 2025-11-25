# Pathway VectorStore Implementation - Complete Guide

## Overview

The FinRAG system now uses **Pathway's VectorStore API** (`pathway.xpacks.llm.vector_store`) with pre-computed embeddings. This provides an optimal architecture where:

1. **You handle**: Document parsing and embedding creation
2. **Pathway handles**: Vector indexing and similarity search

## Architecture

```
Your Application
    ↓
Documents → Parse → Create Embeddings
    ↓
PathwayVectorStore (Static/Batch Mode)
    ├── Pre-computed embeddings
    ├── NumPy-based search (optimized)
    └── Pathway table structure (ready for streaming)
    
PathwayVectorStoreServer (Streaming Mode)
    ├── Pathway VectorStoreServer
    ├── Custom embedder (returns pre-computed embeddings)
    ├── HTTP REST API
    └── Real-time query serving
```

## Implementation Details

### 1. Static/Batch Mode (Default)

For most use cases with pre-computed embeddings:

```python
from finrag.vectorstore import PathwayVectorStore, PathwayConfig
from finrag.core.clustering import ClusterNode
import numpy as np

# Configuration
config = PathwayConfig(
    dimension=1536,
    metric="cosine",
    index_type="usearch"
)

store = PathwayVectorStore(config)

# Add nodes with YOUR pre-computed embeddings
nodes = [
    ClusterNode(
        node_id="node_1",
        text="Your document text",
        embedding=your_embedding_array,  # np.ndarray from YOUR embedding model
        level=0,
        metadata={"sector": "technology"}
    ),
    # ... more nodes
]

store.add_nodes(nodes)
store.build_index()

# Search with YOUR query embedding
query_embedding = your_embedding_model.embed("What are the revenue trends?")
results = store.search(query_embedding, k=10)
```

**How it works:**
- You provide pre-computed embeddings (numpy arrays)
- Internal storage uses efficient NumPy computation
- Maintains Pathway-compatible structure
- Optimized for batch processing

### 2. Streaming Mode (Advanced)

For real-time updates and HTTP API serving:

```python
from finrag.vectorstore import PathwayVectorStoreServer, PathwayConfig

# Enable streaming
config = PathwayConfig(
    enable_streaming=True,
    host="0.0.0.0",
    port=8754,
    dimension=1536
)

server = PathwayVectorStoreServer(config)
server.add_nodes(nodes)  # Your nodes with pre-computed embeddings

# Start server (blocks or runs in thread)
server.start_server()

# Server endpoints:
# POST http://localhost:8754/v1/retrieve - Query with text
# GET  http://localhost:8754/v1/statistics - Get stats
# GET  http://localhost:8754/v1/inputs - List documents
```

**How it works:**
- Uses `pathway.xpacks.llm.vector_store.VectorStoreServer`
- Custom embedder returns YOUR pre-computed embeddings
- Documents stored temporarily for Pathway's file connector
- HTTP REST API for querying
- Supports streaming updates

### 3. Client Usage (with Streaming Server)

```python
from pathway.xpacks.llm.vector_store import VectorStoreClient

client = VectorStoreClient(host="localhost", port=8754)

# Query
results = client.query("What are the revenue trends?", k=5)
for result in results:
    print(f"Text: {result['text']}")
    print(f"Score: {result['dist']}")

# Get statistics
stats = client.get_vectorstore_statistics()
print(f"Indexed documents: {stats['indexed_data_objects']}")
```

## Key Features

### Pre-computed Embeddings
The implementation is optimized for scenarios where you already have embeddings:

```python
# Your embedding pipeline
documents = parse_financial_documents(pdf_path)
embeddings = your_model.embed(documents)  # Could be OpenAI, Cohere, etc.

# FinRAG nodes
nodes = [
    ClusterNode(
        node_id=f"doc_{i}",
        text=doc.text,
        embedding=embeddings[i],  # YOUR pre-computed embedding
        level=0,
        metadata=doc.metadata
    )
    for i, doc in enumerate(documents)
]

# Store them
store.add_nodes(nodes)
```

### Custom Embedder (for Streaming)
When using `PathwayVectorStoreServer`, a custom embedder is created that:

1. Receives document text from Pathway
2. Looks up pre-computed embedding by document ID
3. Returns the cached embedding (no re-computation)

```python
# Internal implementation
@pw.udf
async def custom_embedder(text: str, metadata: dict) -> list[float]:
    \"\"\"Returns pre-computed embedding from cache.\"\"\"
    node_id = extract_node_id(metadata)
    if node_id in embedding_cache:
        return embedding_cache[node_id].tolist()
    return [0.0] * dimension  # Fallback
```

### Metadata Filtering
Both modes support powerful metadata filtering:

```python
# Filter by level
results = store.search(
    query_embedding,
    k=10,
    filter_level=0  # Only leaf nodes
)

# Filter by metadata
results = store.search(
    query_embedding,
    k=10,
    filter_metadata={
        "sector": "technology",
        "year": 2024
    }
)

# Combined filters
results = store.search(
    query_embedding,
    k=10,
    filter_level=1,
    filter_metadata={"sector": "technology"}
)
```

## Configuration Options

```python
@dataclass
class PathwayConfig:
    # Server configuration (for streaming mode)
    host: str = "127.0.0.1"
    port: int = 8754
    
    # Vector store configuration
    dimension: int = 1536  # Must match your embeddings
    metric: str = "cosine"  # cosine, l2, ip (inner product)
    
    # Index configuration
    index_type: str = "usearch"  # usearch, brute_force
    ef_construction: int = 200  # HNSW parameter
    ef_search: int = 50  # HNSW parameter
    m: int = 16  # HNSW parameter
    
    # Persistence
    persistence_path: Optional[str] = None
    
    # Streaming mode
    enable_streaming: bool = False  # Set True for VectorStoreServer
```

### Metric Options

- **cosine**: Best for normalized embeddings (OpenAI, Cohere, etc.)
  - Range: [-1, 1], higher is more similar
  - Recommended for most cases

- **l2**: Euclidean distance
  - Lower distance = more similar
  - Good for non-normalized embeddings

- **ip**: Inner product (dot product)
  - Higher value = more similar
  - Fastest computation
  - Good for magnitude-aware similarity

### Index Type

- **usearch**: Fast approximate nearest neighbor search
  - Uses HNSW algorithm
  - Best for large datasets (>10k vectors)
  - Configurable via `ef_construction`, `ef_search`, `m`

- **brute_force**: Exact search
  - Computes all similarities
  - Best for small datasets (<10k vectors)
  - No configuration needed

## Integration with FinRAG

### Basic Usage

```python
from finrag import FinRAG, FinRAGConfig
from finrag.vectorstore import PathwayConfig

# Configure
config = FinRAGConfig()
pathway_config = PathwayConfig(
    dimension=1536,
    metric="cosine"
)

# Initialize with Pathway
finrag = FinRAG(
    config=config,
    use_pathway=True,
    pathway_config=pathway_config
)

# Build tree (embeddings created automatically)
finrag.build_tree(documents)

# Query
response = finrag.query("What are the key financial metrics?")
```

### With Retriever

```python
from finrag.core.retrieval_pathway import RAPTORRetriever

# Retriever automatically uses PathwayVectorStore
retriever = RAPTORRetriever(
    tree=finrag.tree,
    embedding_model=finrag.embedding_model,
    use_pathway=True,
    pathway_config=pathway_config
)

# Different retrieval methods
results = retriever.retrieve(
    "financial performance",
    method="tree_traversal",  # Hierarchical search
    k=10
)

results = retriever.retrieve(
    "financial performance",
    method="collapsed_tree",  # Flat search across all nodes
    k=10
)

results = retriever.retrieve(
    "technology sector analysis",
    method="metadata_filtered",  # Filtered search
    metadata_filters={"sector": "technology"}
)
```

## Performance Considerations

### When to Use Streaming Mode

✅ **Use Streaming Mode when:**
- You need HTTP REST API access
- Documents are continuously added/updated
- Multiple clients query the same index
- You want real-time updates

❌ **Don't use Streaming Mode when:**
- You have a static dataset
- Running batch processing
- Single-process application
- Embeddings rarely change

### Optimization Tips

1. **Choose the right metric:**
   - Cosine for normalized embeddings
   - IP (inner product) for fastest computation
   - L2 for Euclidean distance

2. **Tune index parameters:**
   ```python
   config = PathwayConfig(
       index_type="usearch",
       ef_construction=400,  # Higher = better quality, slower build
       ef_search=100,  # Higher = better recall, slower search
       m=32  # Higher = better quality, more memory
   )
   ```

3. **Use filtering strategically:**
   ```python
   # Filter first, then search (faster)
   results = store.search(
       query_embedding,
       k=10,
       filter_metadata={"year": 2024}  # Reduces search space
   )
   ```

4. **Batch operations:**
   ```python
   # Add many nodes at once
   store.add_nodes(large_node_list)
   store.build_index()  # Build once
   ```

## Fallback Behavior

The implementation gracefully handles Pathway availability:

```python
# If Pathway not installed
# ✓ Automatically falls back to NumPy
# ✓ Same API, same results
# ✓ Slightly slower for very large datasets

store = PathwayVectorStore(config)
# Uses NumPy if Pathway unavailable
```

## Example: Complete Pipeline

```python
import numpy as np
from finrag.vectorstore import PathwayVectorStore, PathwayConfig
from finrag.core.clustering import ClusterNode

# 1. Your embedding pipeline
documents = [
    "Company A reported strong Q4 earnings...",
    "Market analysis shows positive trends...",
    "Technology sector experiencing growth..."
]

# YOUR embedding model (OpenAI, Cohere, local model, etc.)
embeddings = your_embedding_model.embed(documents)

# 2. Create nodes
nodes = []
for i, (doc, emb) in enumerate(zip(documents, embeddings)):
    node = ClusterNode(
        node_id=f"doc_{i}",
        text=doc,
        embedding=np.array(emb),  # YOUR embedding
        level=0,
        metadata={"source": "earnings_report"}
    )
    nodes.append(node)

# 3. Build index
config = PathwayConfig(dimension=len(embeddings[0]))
store = PathwayVectorStore(config)
store.add_nodes(nodes)
store.build_index()

# 4. Query with YOUR query embedding
query = "financial performance"
query_embedding = your_embedding_model.embed([query])[0]

results = store.search(query_embedding, k=3)

# 5. Use results
for node, score in results:
    print(f"Score: {score:.4f}")
    print(f"Text: {node.text}")
    print()
```

## API Reference

### PathwayVectorStore

```python
class PathwayVectorStore:
    def __init__(self, config: PathwayConfig = None)
    def add_nodes(self, nodes: List[ClusterNode]) -> None
    def build_index(self) -> None
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        filter_level: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[ClusterNode, float]]
    def search_by_metadata(
        self,
        metadata_filters: Dict[str, Any],
        k: Optional[int] = None
    ) -> List[ClusterNode]
    def get_node(self, node_id: str) -> Optional[ClusterNode]
    def get_all_nodes(self) -> List[ClusterNode]
    def get_statistics(self) -> Dict[str, Any]
    def save(self, path: str) -> None
    @classmethod
    def load(cls, path: str) -> 'PathwayVectorStore'
    def clear(self) -> None
```

### PathwayVectorStoreServer

```python
class PathwayVectorStoreServer(PathwayVectorStore):
    def start_server(self) -> None
    def stop_server(self) -> None
```

## Summary

✅ **What's implemented:**
- Pathway VectorStore integration with pre-computed embeddings
- Custom embedder for VectorStoreServer
- HTTP REST API via `run_server()`
- Metadata filtering and level filtering
- NumPy fallback for compatibility
- Streaming and static modes

✅ **How it works:**
- You provide embeddings (from ANY embedding model)
- Static mode: Efficient NumPy-based search
- Streaming mode: Pathway VectorStoreServer with custom embedder
- Custom embedder returns your cached embeddings

✅ **Benefits:**
- No re-computation of embeddings
- Full control over embedding pipeline
- Flexible: Works with any embedding model
- Efficient: Optimized for pre-computed embeddings
- Scalable: Supports streaming for real-time updates

The implementation is production-ready and optimized for your use case: **separate embedding generation with Pathway's powerful vector search capabilities**.
