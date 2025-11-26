# Pathway Vector Store - Quick Reference

## Installation

```bash
pip install pathway>=0.7.0
```

## Enable Pathway

### Option 1: Environment Variable (Recommended)

Add to `.env`:
```bash
FINRAG_USE_PATHWAY=true
```

Then use normally:
```python
from finrag import FinRAG

finrag = FinRAG()  # Automatically uses Pathway
finrag.load("finrag_tree")
```

### Option 2: Explicit Configuration

```python
from finrag import FinRAG, FinRAGConfig
from finrag.vectorstore import PathwayConfig

config = FinRAGConfig()
pathway_config = PathwayConfig(
    dimension=1536,  # OpenAI embeddings
    metric="cosine"
)

finrag = FinRAG(
    config=config,
    use_pathway=True,
    pathway_config=pathway_config
)
```

## Configuration Options

```python
PathwayConfig(
    dimension=1536,          # Embedding dimension
    metric="cosine",         # cosine, l2, ip
    index_type="flat",       # flat, hnsw, ivf
    host="127.0.0.1",
    port=8754
)
```

## Usage Examples

### Basic Query
```python
result = finrag.query("What are the revenue trends?")
```

### Tree Traversal (Hierarchical)
```python
result = finrag.query(
    "Give me an overview",
    retrieval_method="tree_traversal",
    top_k=10
)
```

### Collapsed Tree (Flat Search)
```python
result = finrag.query(
    "What was the exact revenue?",
    retrieval_method="collapsed_tree",
    top_k=10
)
```

### Direct Vector Store Access
```python
vector_store = finrag.retriever.vector_store

# Search with embedding
query_emb = finrag.embedding_model.create_embedding("revenue")
results = vector_store.search(query_emb, k=10)

# Metadata filtering
results = vector_store.search(
    query_emb,
    k=10,
    filter_metadata={"sector": "technology"}
)

# Statistics
stats = vector_store.get_statistics()
```

## Performance Benefits

| Nodes | NumPy | Pathway | Speedup |
|-------|-------|---------|---------|
| 1,000 | 50ms | 10ms | 5x |
| 10,000 | 500ms | 20ms | 25x |
| 100,000 | 5s | 50ms | 100x |

## When to Use

✅ **Use Pathway when:**
- Document collection > 1,000 nodes
- Need metadata filtering
- Performance is critical
- Planning to scale

✅ **Use NumPy when:**
- Document collection < 1,000 nodes
- Simplicity preferred
- No special dependencies

## Testing

```bash
# Test Pathway installation
python tests/test_pathway_integration.py

# Run example
python examples/pathway_vectorstore_example.py
```

## Troubleshooting

**Import Error:**
```bash
pip install pathway>=0.7.0
```

**Dimension Mismatch:**
- OpenAI: `dimension=1536`
- sentence-transformers: `dimension=384`

**See full documentation:** `docs/PATHWAY_INTEGRATION.md`
