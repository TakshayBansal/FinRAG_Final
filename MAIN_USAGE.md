# FinRAG Main Pipeline

Complete pipeline demonstrating all FinRAG features with **Pathway VectorStore as primary storage**.

## Features

✅ **Build Tree** - Create RAPTOR tree from PDFs with Pathway VectorStore  
✅ **Update Tree** - Incrementally add new documents  
✅ **Query System** - Retrieve information using vector similarity search  
✅ **Score Stocks** - Calculate ensemble scores (quantitative + sentiment)

## Quick Start

### 1. Build Initial Tree

```bash
python main.py --mode build --data-dir data
```

This will:
- Load all PDFs from `data/` directory
- Build hierarchical RAPTOR tree with metadata clustering
- Store embeddings in **Pathway VectorStore** (primary)
- Save JSON backup (structure only)
- Save to `finrag_tree/` directory

### 2. Update Tree with New Documents

```bash
python main.py --mode update
```

This will:
- Load existing tree
- Process new PDFs from `data/`
- Add new leaf nodes
- Rebuild parent layers
- Update Pathway VectorStore incrementally

### 3. Query the System

```bash
python main.py --mode query --question "What is Apple's recent performance?"
```

Options:
- `--retrieval-method`: `tree_traversal`, `collapsed_tree`, etc.
- `--top-k`: Number of results (default: 5)

### 4. Score a Stock

```bash
python main.py --mode score --ticker AAPL
```

This will:
- Fetch financial data from Yahoo Finance
- Calculate quantitative metrics
- Use RAG to generate sentiment analysis
- Compute ensemble score (40% quant, 60% sentiment)
- Save results to `output/AAPL_score.json`

### 5. Run Full Pipeline

```bash
python main.py --mode all --ticker MSFT
```

Runs: Build → Query → Score

## Storage Architecture

```
Primary Storage:  Pathway VectorStore (HNSW index)
                  ↓
                  - Fast similarity search (O(log n))
                  - In-memory or disk-based
                  - Supports incremental updates
                  - Can serve via HTTP API

Backup Storage:   JSON files
                  ↓
                  - Tree structure
                  - Node metadata
                  - Embeddings (fallback)
```

### Why Pathway as Primary?

1. **Performance**: HNSW index provides O(log n) vs O(n) for NumPy
2. **Scalability**: Can handle millions of vectors
3. **Real-time**: Supports streaming updates
4. **Production-ready**: HTTP API for client-server deployment

## Configuration

### Pathway VectorStore Settings

```python
PathwayConfig(
    host="127.0.0.1",      # Server host
    port=8754,             # Server port
    dimension=1536,        # Embedding dimension (OpenAI)
    metric="cosine",       # Distance metric
    index_type="usearch",  # HNSW index
    enable_streaming=False # Static mode (faster for single-machine)
)
```

### FinRAG Settings

```python
FinRAGConfig(
    use_metadata_clustering=True,  # Hierarchical clustering
    tree_depth=4,                   # Max tree levels
    chunk_size=512,                 # Chunk size for documents
    chunk_overlap=50,               # Overlap between chunks
)
```

## Command Reference

### Build Tree

```bash
# Basic build
python main.py --mode build

# Force rebuild
python main.py --mode build --force-rebuild

# Custom paths
python main.py --mode build --tree-path my_tree --data-dir my_data
```

### Update Tree

```bash
# Add new PDFs from data directory
python main.py --mode update

# Custom tree path
python main.py --mode update --tree-path my_tree
```

### Query

```bash
# Basic query
python main.py --mode query --question "Your question here"

# With options
python main.py --mode query \
    --question "What are the tech companies?" \
    --retrieval-method tree_traversal \
    --top-k 10
```

### Score Stock

```bash
# Score a stock
python main.py --mode score --ticker AAPL

# Different ticker
python main.py --mode score --ticker MSFT
```

## Output Files

```
finrag_tree/
├── tree.json                    # JSON backup (structure + embeddings)
├── tree.pkl                     # Pickle (optional, faster loading)
└── pathway_vectorstore/         # Pathway VectorStore (PRIMARY)
    ├── hierarchy.json           # Node hierarchy
    ├── embeddings.npy           # Embeddings (static mode)
    └── server_config.json       # Server config (streaming mode)

output/
├── AAPL_score.json             # Stock scores
├── MSFT_score.json
└── ...
```

## API Usage

You can also use the pipeline programmatically:

```python
from main import FinRAGPipeline

# Initialize
pipeline = FinRAGPipeline(
    tree_path="finrag_tree",
    data_dir="data"
)

# Build tree
pipeline.build_tree()

# Query
result = pipeline.query("What is Apple's revenue?")
print(result['answer'])

# Score
score = pipeline.score_stock("AAPL")
print(f"Ensemble Score: {score['scores']['ensemble']:.2f}")

# Update
pipeline.update_tree(["new_doc1.pdf", "new_doc2.pdf"])
```

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- `pathway[xpack-llm]` - Pathway VectorStore
- `openai` - OpenAI API (or use open-source fallback)
- `yfinance` - Financial data
- `pypdf2` - PDF parsing
- `numpy`, `scikit-learn` - ML operations

## Environment Variables

Create `.env` file:

```bash
# OpenAI (optional, will use open-source if not provided)
OPENAI_API_KEY=your_key_here

# LlamaParse (optional, for better PDF parsing)
LLAMAPARSE_API_KEY=your_key_here
```

## Performance Tips

### For Large Trees (>10k nodes)

1. Use **streaming mode** for continuous updates:
   ```python
   PathwayConfig(enable_streaming=True)
   ```

2. Increase **batch size** for embeddings:
   ```python
   # In finrag.py, line ~270
   batch_size = 500  # default: 100
   ```

3. Use **pickle** for faster loading:
   - Automatically saved if possible
   - Loads 10x faster than JSON

### For Small Trees (<1k nodes)

1. Use **static mode** (default):
   ```python
   PathwayConfig(enable_streaming=False)
   ```

2. Keep everything in-memory:
   - No server overhead
   - NumPy fallback is sufficient

## Troubleshooting

### "No tree found"

**Solution**: Build tree first
```bash
python main.py --mode build
```

### "No PDF files found"

**Solution**: Add PDFs to data directory
```bash
mkdir -p data
# Copy PDFs to data/
python main.py --mode build
```

### "Pathway VectorStore not available"

**Solution**: Install Pathway
```bash
pip install pathway[xpack-llm]
```

Note: Falls back to NumPy if Pathway unavailable

### Import errors

**Solution**: Ensure all dependencies installed
```bash
pip install -r requirements.txt
```

## Examples

### Example 1: Tech Stock Analysis

```bash
# Build tree with tech company reports
python main.py --mode build --data-dir tech_reports

# Query
python main.py --mode query --question "Compare Apple and Microsoft"

# Score multiple stocks
python main.py --mode score --ticker AAPL
python main.py --mode score --ticker MSFT
python main.py --mode score --ticker GOOGL
```

### Example 2: Incremental Updates

```bash
# Build initial tree with Q1 reports
python main.py --mode build

# Add Q2 reports (put new PDFs in data/)
python main.py --mode update

# Add Q3 reports
python main.py --mode update

# Query covers all quarters
python main.py --mode query --question "What's the revenue trend?"
```

### Example 3: Production Deployment

```bash
# Enable streaming mode for production
# Edit main.py line 94:
enable_streaming=True

# Build tree
python main.py --mode build

# Server now runs on http://127.0.0.1:8754
# Clients can connect and query in real-time
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FinRAGPipeline                       │
│                                                          │
│  ┌────────────┐  ┌────────────┐  ┌─────────────────┐  │
│  │   Build    │  │   Update   │  │     Query       │  │
│  │   Tree     │→ │   Tree     │→ │    System       │  │
│  └────────────┘  └────────────┘  └─────────────────┘  │
│         ↓              ↓                   ↓            │
│  ┌──────────────────────────────────────────────────┐  │
│  │         Pathway VectorStore (PRIMARY)            │  │
│  │         - HNSW index for fast search             │  │
│  │         - Incremental updates                     │  │
│  │         - Static or streaming mode                │  │
│  └──────────────────────────────────────────────────┘  │
│         ↓              ↓                   ↓            │
│  ┌──────────────────────────────────────────────────┐  │
│  │         JSON Backup (structure only)             │  │
│  └──────────────────────────────────────────────────┘  │
│                                                          │
│  ┌─────────────────────────────────────────────────┐   │
│  │              Stock Scoring                       │   │
│  │  - Quantitative metrics (Yahoo Finance)          │   │
│  │  - Sentiment analysis (RAG + OpenAI)             │   │
│  │  - Ensemble scoring (weighted combination)       │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Summary

This main.py provides a **production-ready pipeline** with:

✅ **Pathway VectorStore as primary storage** - fast, scalable, production-ready  
✅ **Incremental updates** - add documents without rebuilding  
✅ **Complete scoring pipeline** - quantitative + sentiment analysis  
✅ **CLI and API** - use from command line or Python code  
✅ **Robust error handling** - graceful fallbacks and logging

**Start using it:**
```bash
python main.py --mode all --ticker AAPL
```
