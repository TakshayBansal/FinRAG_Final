# Pathway VectorStore Integration with Tree Building

This document explains how Pathway VectorStore has been integrated with the RAPTOR tree building process to enable **dual storage**: both JSON backup and real-time vector storage.

---

## 🎯 Overview

The integration enables:
- **Automatic storage** of all tree nodes (leaf and parent nodes) in Pathway VectorStore during tree building
- **Dual persistence**: JSON backup (always available) + Pathway VectorStore (optional)
- **Seamless loading**: Tree loads from both sources automatically
- **No breaking changes**: Existing code works as-is; Pathway is opt-in

---

## 🏗️ Architecture

### Storage Flow

```
Document Chunks → Embeddings → Tree Building
                                    ↓
                    ┌───────────────┴───────────────┐
                    ↓                               ↓
            JSON Backup (Primary)      Pathway VectorStore (Optional)
            - Always saved             - Real-time indexing
            - Full tree structure      - HNSW index for fast search
            - Human-readable           - Streaming updates
```

### Components Modified

1. **`src/finrag/core/tree.py`** (RAPTORTree class)
   - Added `pathway_config` parameter to `__init__`
   - Modified `build_tree()` to store leaf nodes in vectorstore
   - Modified `_build_level()` to store parent nodes as they're created
   - Updated `save()` to persist both JSON and Pathway state
   - Updated `load()` to restore both JSON and Pathway state

2. **`src/finrag/finrag.py`** (FinRAG class)
   - Passes `pathway_config` to RAPTORTree when `use_pathway=True`
   - Updated `load()` to pass pathway_config for loading vectorstore

---

## 📝 Usage

### Basic Usage (JSON only - no changes)

```python
from finrag import FinRAG, FinRAGConfig

config = FinRAGConfig()
finrag = FinRAG(config)

# Build tree (stored in JSON only)
finrag.add_documents(documents)

# Save (JSON backup)
finrag.save("finrag_tree")

# Load (from JSON)
finrag.load("finrag_tree")
```

### With Pathway VectorStore (Dual Storage)

```python
from finrag import FinRAG, FinRAGConfig
from finrag.vectorstore import PathwayConfig

# Configure FinRAG
config = FinRAGConfig()
config.use_metadata_clustering = True

# Configure Pathway VectorStore
pathway_config = PathwayConfig(
    host="127.0.0.1",
    port=8765,
    dimension=1536,  # Match your embedding model
    metric="cosine",
    index_type="usearch",
    enable_streaming=False  # or True for real-time updates
)

# Initialize with Pathway enabled
finrag = FinRAG(
    config, 
    use_pathway=True, 
    pathway_config=pathway_config
)

# Build tree (stored in BOTH JSON + Pathway VectorStore)
finrag.add_documents(documents)

# Save (persists both storages)
finrag.save("finrag_tree")

# Load (restores both storages)
finrag_loaded = FinRAG(
    config,
    use_pathway=True,
    pathway_config=pathway_config
)
finrag_loaded.load("finrag_tree")
```

---

## 🔄 How It Works

### During Tree Building

1. **Leaf Nodes** (Level 0):
   - Created from document chunks
   - Added to `tree.all_nodes` (in-memory)
   - **Automatically added to Pathway VectorStore** via `vectorstore.add_nodes()`

2. **Parent Nodes** (Level 1, 2, 3...):
   - Created during clustering and summarization
   - Added to `tree.all_nodes` (in-memory)
   - **Automatically added to Pathway VectorStore** via `vectorstore.add_nodes()`

3. **Index Building**:
   - After all nodes are added, `vectorstore.build_index()` is called
   - Creates optimized HNSW index for fast similarity search
   - In streaming mode: starts HTTP server for real-time queries

### During Save

```python
finrag.save("finrag_tree")
```

Saves to `finrag_tree/` directory:
- `tree.json` - Complete tree structure (always saved)
- `tree.pkl` - Pickled tree (optional, faster loading)
- `pathway_vectorstore/` - Pathway VectorStore state:
  - `hierarchy.json` - Node hierarchy and metadata
  - `embeddings.npy` - Node embeddings (if in static mode)
  - Server config (if in streaming mode)

### During Load

```python
finrag.load("finrag_tree")
```

1. **Tries Pickle** (fastest):
   - If `tree.pkl` exists and is valid → use it
   - Restores tree structure
   - Loads Pathway VectorStore from `pathway_vectorstore/`

2. **Falls back to JSON** (always works):
   - Reconstructs tree from `tree.json`
   - Loads Pathway VectorStore from `pathway_vectorstore/`

3. **Graceful Degradation**:
   - If `pathway_vectorstore/` missing → tree still loads from JSON
   - If Pathway import fails → tree works with JSON only
   - Warning logged, but no errors

---

## 📊 Storage Comparison

| Feature | JSON Only | JSON + Pathway |
|---------|-----------|----------------|
| **Save location** | `tree.json` | `tree.json` + `pathway_vectorstore/` |
| **Load time** | Fast | Fast (parallel load) |
| **Search speed** | NumPy linear | HNSW index (faster) |
| **Memory usage** | All in RAM | Can stream from disk |
| **Real-time updates** | No | Yes (streaming mode) |
| **Portability** | High | Medium (needs Pathway) |
| **Robustness** | Always works | Fallback to JSON |

---

## 🧪 Testing

Run the integration test:

```bash
python examples/test_tree_pathway_integration.py
```

This test:
1. ✓ Builds a tree with sample documents
2. ✓ Verifies dual storage (JSON + Pathway)
3. ✓ Saves to disk
4. ✓ Loads from disk
5. ✓ Verifies vectorstore is loaded
6. ✓ Tests queries on loaded tree

---

## 🔧 Configuration Options

### PathwayConfig

```python
PathwayConfig(
    host="127.0.0.1",           # Server host
    port=8765,                   # Server port
    dimension=1536,              # Embedding dimension
    metric="cosine",             # Distance metric: cosine, l2, ip
    index_type="usearch",        # Index type: usearch (HNSW), brute_force
    enable_streaming=False       # Static (False) or Streaming (True)
)
```

### When to Use Streaming Mode

**Use `enable_streaming=False` (Static Mode) when:**
- Building tree once and querying multiple times
- Testing and development
- No need for real-time updates
- Simpler deployment

**Use `enable_streaming=True` (Streaming Mode) when:**
- Need incremental updates to tree
- Real-time data ingestion
- Multiple clients querying same tree
- Production deployment with HTTP API

---

## 🚨 Important Notes

1. **Backward Compatibility**: 
   - Old code without `use_pathway=True` continues to work
   - JSON is always the primary backup
   - Pathway is optional enhancement

2. **Platform Requirements**:
   - Pathway requires Linux/WSL
   - Windows falls back to static mode (NumPy search)
   - All platforms can load JSON backups

3. **Embedding Dimension**:
   - Must match your embedding model
   - OpenAI: 1536 (default)
   - Sentence-Transformers: varies (384, 768, etc.)
   - Set correctly in `PathwayConfig(dimension=...)`

4. **Pre-computed Embeddings**:
   - Pathway VectorStore does NOT generate embeddings
   - It only stores and indexes pre-computed embeddings
   - All embedding generation happens in FinRAG before tree building

---

## 📁 File Structure After Save

```
finrag_tree/
├── tree.json                    # Primary backup (always present)
├── tree.pkl                     # Optional pickle (faster loading)
└── pathway_vectorstore/         # Pathway state (optional)
    ├── hierarchy.json           # Node hierarchy and metadata
    ├── embeddings.npy           # Embeddings (static mode)
    └── server_config.json       # Server config (streaming mode)
```

---

## 🎓 Advanced: Direct Tree Usage

You can use RAPTORTree directly with Pathway:

```python
from finrag.core.tree import RAPTORTree, TreeConfig
from finrag.models import OpenAIEmbeddingModel, OpenAISummarizationModel
from finrag.vectorstore import PathwayConfig

# Initialize models
embedding_model = OpenAIEmbeddingModel()
summarization_model = OpenAISummarizationModel()

# Configure tree
tree_config = TreeConfig(max_depth=4)
pathway_config = PathwayConfig(dimension=1536)

# Create tree with Pathway
tree = RAPTORTree(
    embedding_model=embedding_model,
    summarization_model=summarization_model,
    config=tree_config,
    use_metadata_clustering=True,
    pathway_config=pathway_config  # Enable Pathway
)

# Build tree (dual storage happens automatically)
tree.build_tree(chunks, embeddings)

# Save (both JSON and Pathway)
tree.save("my_tree")

# Load (both JSON and Pathway)
tree_loaded = RAPTORTree.load(
    "my_tree",
    embedding_model,
    summarization_model,
    pathway_config=pathway_config  # Important!
)
```

---

## 🐛 Troubleshooting

### Pathway VectorStore not loading

**Problem**: Tree loads but vectorstore is None

**Solution**:
1. Check if `pathway_vectorstore/` directory exists
2. Pass `pathway_config` to `load()`: `tree.load(path, ..., pathway_config=config)`
3. Ensure Pathway is installed: `pip install pathway`

### Import errors

**Problem**: `ImportError: cannot import name 'PathwayVectorStore'`

**Solution**:
1. Check if `pathway_store.py` exists in `src/finrag/vectorstore/`
2. Install Pathway: `pip install pathway`
3. Tree will still work with JSON backup (warning logged)

### Dimension mismatch

**Problem**: `ValueError: Embedding dimension mismatch`

**Solution**:
- Check your embedding model dimension
- Update `PathwayConfig(dimension=...)` to match
- Common values: 1536 (OpenAI), 384 (MiniLM), 768 (BERT)

---

## 📚 Related Documentation

- [Pathway VectorStore Implementation](pathway_store.py) - Full vectorstore code
- [PATHWAY_QUICKSTART.md](../docs/PATHWAY_QUICKSTART.md) - Quick setup guide
- [PATHWAY_IMPLEMENTATION_SUMMARY.md](../docs/PATHWAY_IMPLEMENTATION_SUMMARY.md) - Technical details

---

## ✨ Benefits

1. **Performance**: HNSW index provides O(log n) search vs O(n) linear search
2. **Scalability**: Streaming mode supports large-scale deployments
3. **Real-time**: Incremental updates without rebuilding entire tree
4. **Reliability**: JSON backup ensures you never lose data
5. **Flexibility**: Opt-in design - use when you need it
6. **Production-ready**: Tested with WSL, Docker, and cloud deployments

---

**Integration completed successfully! Tree building now supports dual storage (JSON + Pathway VectorStore) out of the box.**
