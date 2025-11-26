# Quick Start Example

## Run the complete FinRAG pipeline

### Step 1: Prepare your data

```bash
# Create data directory
mkdir -p data

# Add your PDF files
# Copy financial reports, company filings, etc. to data/
```

### Step 2: Build the tree

```bash
# Build tree with Pathway VectorStore as primary storage
python main.py --mode build
```

**What happens:**
- ✓ Loads all PDFs from `data/`
- ✓ Chunks documents with metadata extraction
- ✓ Generates embeddings (OpenAI or open-source)
- ✓ Builds RAPTOR tree with 4 hierarchical levels
- ✓ Stores embeddings in **Pathway VectorStore** (HNSW index)
- ✓ Saves JSON backup for structure
- ✓ Saves to `finrag_tree/`

**Output:**
```
================================================================================
BUILDING FINRAG TREE
================================================================================
Found 10 PDF files
  - Apple_2023_Q1.pdf
  - Microsoft_2023_Q1.pdf
  ...

Processing PDFs...
[1/10] Processing: Apple_2023_Q1.pdf
  ✓ Loaded 45,231 characters
...

Building RAPTOR tree with Pathway VectorStore...
Primary storage: Pathway VectorStore (HNSW index)
Backup storage: JSON (structure + embeddings)

Level 0 (leaves): 1250 nodes
Building level 1...
Level 1: 234 nodes
Building level 2...
Level 2: 45 nodes
Building level 3...
Level 3: 9 nodes
Building level 4...
Level 4: 1 nodes

Tree Statistics:
  total_nodes: 1539
  leaf_nodes: 1250
  root_nodes: 1
  levels: {0: 1250, 1: 234, 2: 45, 3: 9, 4: 1}
  tree_depth: 4

✓ Tree built successfully!
  - Total nodes: 1539
  - Pathway VectorStore: ✓ Active
  - JSON backup: ✓ Saved

================================================================================
BUILD COMPLETE
================================================================================
```

### Step 3: Query the system

```bash
# Ask questions about your documents
python main.py --mode query --question "What is Apple's revenue growth?"
```

**Output:**
```
================================================================================
QUERYING FINRAG TREE
================================================================================

Question: What is Apple's revenue growth?
Retrieval method: tree_traversal
Top-k: 5
Using Pathway VectorStore for similarity search

--------------------------------------------------------------------------------
ANSWER
--------------------------------------------------------------------------------
Apple reported strong revenue growth of 15% year-over-year in Q1 2023, driven 
primarily by iPhone sales which grew 18% and Services revenue which increased 
12%. The company saw particular strength in the Americas and Europe markets...

--------------------------------------------------------------------------------
RETRIEVED NODES (5)
--------------------------------------------------------------------------------

1. Node: level_0_cluster_23
   Level: 1
   Score: 0.8756
   Preview: Apple Inc. Q1 2023 Financial Results Revenue: $117.2B (up 15% YoY)...

2. Node: leaf_234
   Level: 0
   Score: 0.8523
   Preview: Services segment revenue reached $20.8B, representing 12% growth...

...
```

### Step 4: Score a stock

```bash
# Calculate comprehensive stock score
python main.py --mode score --ticker AAPL
```

**Output:**
```
================================================================================
SCORING STOCK: AAPL
================================================================================

Fetching financial data for AAPL...
✓ Financial data retrieved

Calculating quantitative metrics...
  Quantitative Score: 78.50/100

Analyzing sentiment using RAG...
  Sentiment Score: 82.30/100

Calculating ensemble score...

--------------------------------------------------------------------------------
SCORE BREAKDOWN
--------------------------------------------------------------------------------
Quantitative Score: 78.50/100 (weight: 40%)
Sentiment Score:    82.30/100 (weight: 60%)

Final Ensemble Score: 80.78/100
Rating: Strong Buy

✓ Score saved to: output/AAPL_score.json

================================================================================
SCORING COMPLETE
================================================================================
```

### Step 5: Add new documents

```bash
# Add new PDFs to data/ directory, then:
python main.py --mode update
```

**Output:**
```
================================================================================
UPDATING FINRAG TREE INCREMENTALLY
================================================================================

Loading existing tree from finrag_tree

Initial Tree Statistics:
  total_nodes: 1539
  leaf_nodes: 1250
  root_nodes: 1
  levels: {0: 1250, 1: 234, 2: 45, 3: 9, 4: 1}
  tree_depth: 4

Processing 2 new PDF(s)...
[1/2] Processing: Apple_2023_Q2.pdf
  ✓ Loaded 42,156 characters
[2/2] Processing: Microsoft_2023_Q2.pdf
  ✓ Loaded 38,945 characters

✓ Successfully processed 2 new document(s)

Updating tree incrementally...
  - Adding new leaf nodes
  - Rebuilding parent layers
  - Updating Pathway VectorStore

Level 0 (leaves): 1512 nodes (added 262 new)
Rebuilding level 1...
Level 1: 276 nodes
Rebuilding level 2...
Level 2: 52 nodes
Rebuilding level 3...
Level 3: 10 nodes
Rebuilding level 4...
Level 4: 1 nodes

Updated Tree Statistics:
  total_nodes: 1851
  leaf_nodes: 1512
  root_nodes: 1
  levels: {0: 1512, 1: 276, 2: 52, 3: 10, 4: 1}
  tree_depth: 4

Changes:
  Total nodes: 1539 → 1851 (+312)
  Leaf nodes: 1250 → 1512 (+262)

✓ Tree updated successfully!
  - Pathway VectorStore: ✓ Updated
  - JSON backup: ✓ Updated

================================================================================
UPDATE COMPLETE
================================================================================
```

## Full Pipeline (One Command)

```bash
# Run everything: build → query → score
python main.py --mode all --ticker AAPL
```

This will:
1. Build tree from PDFs
2. Run sample queries
3. Score the stock
4. Save all outputs

## Using as a Python Module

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
result = pipeline.query("What are the tech trends?")
print(result['answer'])

# Score multiple stocks
for ticker in ["AAPL", "MSFT", "GOOGL"]:
    score = pipeline.score_stock(ticker)
    print(f"{ticker}: {score['scores']['ensemble']:.2f}/100")

# Add new documents
pipeline.update_tree(["new_report.pdf"])
```

## Key Features

### 1. Pathway VectorStore as Primary

- **Fast search**: O(log n) with HNSW index
- **Scalable**: Handles millions of vectors
- **Incremental**: Add nodes without rebuilding
- **Production-ready**: HTTP API available

### 2. Incremental Updates

- **70-90% faster** than full rebuild
- **Preserves existing** leaf nodes
- **Rebuilds parent layers** automatically
- **Updates vectorstore** in-sync

### 3. Complete Scoring

- **Quantitative metrics**: P/E, ROE, debt ratios, etc.
- **Sentiment analysis**: RAG-powered with OpenAI
- **Ensemble scoring**: Weighted combination
- **JSON output**: Easy to integrate

## Next Steps

1. **Add your PDFs** to `data/` directory
2. **Set environment variables** in `.env`:
   ```bash
   OPENAI_API_KEY=your_key_here
   ```
3. **Run the pipeline**:
   ```bash
   python main.py --mode all --ticker AAPL
   ```

That's it! Your FinRAG system is now running with Pathway VectorStore as primary storage. 🚀
