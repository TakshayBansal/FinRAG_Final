# Pathway VectorStore Implementation

## Overview

The FinRAG system now uses Pathway's **VectorStore API** directly instead of DocumentStore. This is because embeddings and document parsing are handled separately by your application, making the VectorStore a better fit.

## Key Changes

### 1. From DocumentStore to VectorStore

**Before (DocumentStore approach):**
- Required creating temporary files for documents
- Used custom embedder and parser functions
- More overhead for already-processed embeddings

**After (VectorStore approach):**
- Directly works with pre-computed embeddings
- No file creation needed
- Simpler and more efficient
- Better suited for your use case

### 2. Architecture

```
Your Application
    ↓
Parse Documents → Create Embeddings
    ↓
PathwayVectorStore
    ↓
Pre-computed embeddings → Pathway Table → Similarity Search
```

### 3. API Remains the Same

The external API hasn't changed. You can still use:

```python
from finrag.vectorstore import PathwayVectorStore, PathwayConfig

# Initialize
config = PathwayConfig(
    dimension=1536,
    metric="cosine",
    index_type="usearch"
)
store = PathwayVectorStore(config)

# Add nodes with pre-computed embeddings
store.add_nodes(nodes)

# Build index
store.build_index()

# Search
results = store.search(query_embedding, k=10)
```

## Benefits

1. **Simpler**: No need to create temporary files or custom parsers
2. **More Efficient**: Direct embedding handling without conversion overhead
3. **Better Fit**: VectorStore is designed for pre-computed embeddings
4. **Flexible**: Easy to integrate with your existing embedding pipeline

## Updated Configuration

### PathwayConfig

```python
@dataclass
class PathwayConfig:
    # Server configuration
    host: str = "127.0.0.1"
    port: int = 8754
    
    # Vector store configuration
    dimension: int = 1536  # OpenAI embedding dimension
    metric: str = "cosine"  # Distance metric: cosine, l2, ip
    
    # Index configuration
    index_type: str = "usearch"  # usearch (default), brute_force
    ef_construction: int = 200
    ef_search: int = 50
    m: int = 16
    
    # Persistence
    persistence_path: Optional[str] = None
    
    # Real-time updates
    enable_streaming: bool = False
```

### Key Changes:
- Removed `use_document_store` flag (no longer needed)
- Changed default `index_type` from "flat" to "usearch"
- Simplified configuration for VectorStore usage

## Migration Guide

If you were using the old implementation, no code changes are needed! The API is backward compatible.

### Internal Changes Only:

1. **Import changes** (internal only):
   - `from pathway.xpacks.llm.document_store import DocumentStore` → Removed
   - Now using `pathway.xpacks.llm` for utilities

2. **Build process** (internal only):
   - No more temporary file creation
   - Direct table creation from embeddings
   - Simpler index building

3. **Class rename**:
   - `PathwayDocumentStoreServer` → `PathwayVectorStoreServer`

## Usage Examples

### Basic Usage

```python
from finrag import FinRAG, FinRAGConfig
from finrag.vectorstore import PathwayConfig

# Configure FinRAG
config = FinRAGConfig()
pathway_config = PathwayConfig(
    dimension=1536,
    metric="cosine",
    index_type="usearch"
)

# Initialize with Pathway VectorStore
finrag = FinRAG(
    config=config,
    use_pathway=True,
    pathway_config=pathway_config
)

# Build tree (your embeddings are created here)
finrag.build_tree(documents)

# Query
response = finrag.query("What are the revenue trends?")
```

### Direct VectorStore Usage

```python
from finrag.vectorstore import PathwayVectorStore, PathwayConfig
from finrag.core.clustering import ClusterNode
import numpy as np

# Create config
config = PathwayConfig(dimension=1536)
store = PathwayVectorStore(config)

# Create nodes with your pre-computed embeddings
nodes = [
    ClusterNode(
        node_id="node_1",
        text="Your document text",
        embedding=your_embedding_array,  # np.ndarray
        level=0,
        metadata={"sector": "technology"}
    ),
    # ... more nodes
]

# Add and index
store.add_nodes(nodes)
store.build_index()

# Search with your query embedding
results = store.search(query_embedding, k=10)

# Filter by metadata
results = store.search(
    query_embedding,
    k=10,
    filter_level=0,
    filter_metadata={"sector": "technology"}
)
```

### Streaming Server (Advanced)

```python
from finrag.vectorstore import PathwayVectorStoreServer, PathwayConfig

# Enable streaming
config = PathwayConfig(
    enable_streaming=True,
    host="0.0.0.0",
    port=8754
)

server = PathwayVectorStoreServer(config)
server.add_nodes(nodes)

# Start server (blocks)
server.start_server()
```

## Performance Considerations

1. **Index Type**:
   - `usearch`: Fast approximate search, good for large datasets
   - `brute_force`: Exact search, better for small datasets

2. **Metric**:
   - `cosine`: Best for normalized embeddings (e.g., OpenAI)
   - `l2`: Euclidean distance
   - `ip`: Inner product

3. **Fallback**:
   - If Pathway is not available, automatically falls back to NumPy
   - No code changes needed
   - Transparent to the user

## Installation

Ensure Pathway is installed:

```bash
pip install 'pathway[xpack-llm]'
```

Or use the requirements.txt:

```bash
pip install -r requirements.txt
```

## Troubleshooting

### Pathway Import Errors

If you see import errors for Pathway, it's expected if Pathway is not installed. The system will automatically fall back to NumPy-based search.

To enable Pathway:
```bash
pip install 'pathway[xpack-llm]'
```

### Memory Issues

For large datasets, consider:
1. Using `index_type="usearch"` for approximate search
2. Increasing `ef_construction` and `ef_search` for better quality
3. Enabling persistence with `persistence_path`

### Performance

If searches are slow:
1. Try `metric="ip"` for faster inner product search
2. Reduce `ef_search` for faster (but less accurate) results
3. Consider filtering at the application level before searching

## Summary

The migration to Pathway's VectorStore API provides:
- ✅ Direct embedding support (no file overhead)
- ✅ Simpler architecture
- ✅ Same external API (backward compatible)
- ✅ Better performance for your use case
- ✅ Automatic NumPy fallback

Your existing code continues to work without changes!
