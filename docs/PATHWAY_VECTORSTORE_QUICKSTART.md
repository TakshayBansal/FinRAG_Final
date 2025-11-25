# Quick Reference: Pathway VectorStore

## Key Points

- ✅ Uses `pathway.xpacks.llm.vector_store.VectorStoreServer` for streaming mode
- ✅ You handle embeddings, Pathway handles search
- ✅ Two modes: Static (NumPy-optimized) and Streaming (HTTP API)
- ✅ Custom embedder returns your pre-computed embeddings
- ✅ Automatic fallback to NumPy if Pathway unavailable

## Static Mode (Most Common)

```python
from finrag.vectorstore import PathwayVectorStore, PathwayConfig

config = PathwayConfig(dimension=1536)
store = PathwayVectorStore(config)

# Add nodes with YOUR embeddings
store.add_nodes(nodes)
store.build_index()

# Search with YOUR query embedding
results = store.search(your_query_embedding, k=10)
```

## Streaming Mode (HTTP API)

```python
from finrag.vectorstore import PathwayVectorStoreServer, PathwayConfig

config = PathwayConfig(
    enable_streaming=True,
    host="0.0.0.0",
    port=8754
)

server = PathwayVectorStoreServer(config)
server.add_nodes(nodes)  # With YOUR embeddings
server.start_server()  # Blocks or runs in thread

# Query endpoint: http://localhost:8754/v1/retrieve
```

## With FinRAG

```python
from finrag import FinRAG
from finrag.vectorstore import PathwayConfig

finrag = FinRAG(
    use_pathway=True,
    pathway_config=PathwayConfig(dimension=1536)
)

finrag.build_tree(documents)  # Your embeddings created here
response = finrag.query("question")
```

## Configuration

```python
PathwayConfig(
    dimension=1536,        # Match your embeddings
    metric="cosine",       # cosine, l2, ip
    index_type="usearch",  # usearch, brute_force
    enable_streaming=False # True for HTTP server
)
```

## How It Works

### Static Mode
```
Your Embeddings → PathwayVectorStore → NumPy Search → Results
```

### Streaming Mode
```
Your Embeddings → Custom Embedder → VectorStoreServer → HTTP API
                   (cached lookup)
```

The custom embedder returns your pre-computed embeddings - no re-computation!
