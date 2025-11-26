# FinRAG API Documentation

REST API for FinRAG - Financial Document Query and Stock Scoring System

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements_api.txt
```

### 2. Build the Tree (if not already done)
```bash
python main.py --mode build
```

### 3. Start the API Server
```bash
# Option 1: Using uvicorn directly
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Option 2: Using Python
python api.py
```

The API will be available at: `http://localhost:8000`

Interactive API documentation: `http://localhost:8000/docs`

## API Endpoints

### Health Check
Check if the API is running and systems are initialized.

**GET** `/health`

**Response:**
```json
{
  "status": "healthy",
  "system_loaded": true,
  "scorer_initialized": true,
  "tree_stats": {
    "total_nodes": 2938,
    "tree_depth": 3,
    "leaf_nodes": 1500
  }
}
```

---

### Query System
Ask questions about financial documents.

**POST** `/query`

**Request Body:**
```json
{
  "question": "What is Apple's latest revenue?",
  "retrieval_method": "collapsed_tree",
  "top_k": 10
}
```

**Parameters:**
- `question` (required): Question to ask
- `retrieval_method` (optional): `"collapsed_tree"` or `"tree_traversal"` (default: `"collapsed_tree"`)
- `top_k` (optional): Number of documents to retrieve (default: 10, max: 50)

**Response:**
```json
{
  "answer": "Apple's latest reported revenue is...",
  "question": "What is Apple's latest revenue?",
  "retrieval_method": "collapsed_tree",
  "retrieved_nodes": [
    {
      "node_id": "level_0_cluster_5",
      "level": 0,
      "score": 0.89,
      "text_preview": "Apple Inc reported revenue of..."
    }
  ],
  "success": true
}
```

**GET Alternative:**
```bash
GET /query?question=What%20is%20Apple%27s%20revenue&top_k=10
```

---

### Score Stock
Get comprehensive stock scoring using ensemble methods.

**POST** `/score`

**Request Body:**
```json
{
  "ticker": "AAPL",
  "company_name": "Apple Inc",
  "ticker_suffix": ""
}
```

**For Indian Stocks:**
```json
{
  "ticker": "TCS",
  "company_name": "Tata Consultancy Services",
  "ticker_suffix": ".NS"
}
```

**Parameters:**
- `ticker` (required): Stock ticker symbol
- `company_name` (optional): Company name for RAG queries (defaults to ticker)
- `ticker_suffix` (optional): Ticker suffix (e.g., `.NS` for NSE, `.BO` for BSE)

**Response:**
```json
{
  "ticker": "AAPL",
  "company_name": "Apple Inc",
  "score": 78.5,
  "direction": "bullish",
  "confidence": 85.2,
  "recommendation": "STRONG BUY",
  "time_horizon": "medium-term",
  "component_scores": {
    "sentiment": 82.0,
    "yoy_trends": 75.0,
    "risk_adjusted": 80.0,
    "quantitative": 78.0,
    "llm_judge": 77.0
  },
  "breakdown": {
    "sentiment": {...},
    "yoy_trends": {...},
    "risk_adjusted": {...},
    "quantitative": {...},
    "llm_judge": {...}
  },
  "success": true
}
```

**GET Alternative:**
```bash
GET /score?ticker=AAPL&company_name=Apple
```

---

## Example Usage

### Python (requests)
```python
import requests

# Query
response = requests.post(
    "http://localhost:8000/query",
    json={
        "question": "Compare Apple and Microsoft revenue",
        "top_k": 10
    }
)
print(response.json()["answer"])

# Score
response = requests.post(
    "http://localhost:8000/score",
    json={
        "ticker": "AAPL",
        "company_name": "Apple"
    }
)
result = response.json()
print(f"Score: {result['score']}, Recommendation: {result['recommendation']}")
```

### cURL
```bash
# Query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Apple'\''s revenue?", "top_k": 10}'

# Score
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "company_name": "Apple"}'

# Health Check
curl "http://localhost:8000/health"
```

### JavaScript (fetch)
```javascript
// Query
const queryResponse = await fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    question: "What is Apple's revenue?",
    top_k: 10
  })
});
const queryData = await queryResponse.json();
console.log(queryData.answer);

// Score
const scoreResponse = await fetch('http://localhost:8000/score', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    ticker: "AAPL",
    company_name: "Apple"
  })
});
const scoreData = await scoreResponse.json();
console.log(`Score: ${scoreData.score}, Recommendation: ${scoreData.recommendation}`);
```

## Interactive Documentation

FastAPI provides automatic interactive documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Configuration

### Environment Variables
Create a `.env` file with:
```env
OPENAI_API_KEY=your_openai_key
LLAMA_CLOUD_API_KEY=your_llamaparse_key  # Optional
FINRAG_LLM_MODEL=gpt-4o-mini
FINRAG_SUMMARIZATION_MODEL=gpt-4o-mini
```

### API Settings
Modify in `api.py`:
- **Host**: Change `host="0.0.0.0"` to bind to specific interface
- **Port**: Change `port=8000` to use different port
- **CORS**: Configure `allow_origins` for production use

## Production Deployment

### Using Gunicorn (recommended for production)
```bash
pip install gunicorn
gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

### Using Docker
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install -r requirements.txt -r requirements_api.txt

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t finrag-api .
docker run -p 8000:8000 -v $(pwd)/finrag_tree:/app/finrag_tree finrag-api
```

## Error Handling

The API returns appropriate HTTP status codes:

- **200**: Success
- **400**: Bad request (invalid parameters)
- **500**: Internal server error
- **503**: Service unavailable (system not initialized)

Error response format:
```json
{
  "detail": "Error message describing what went wrong"
}
```

## Performance Notes

- **First request**: May take 2-3 seconds (tree loading + model initialization)
- **Subsequent queries**: ~0.5-2 seconds
- **Scoring**: ~30-60 seconds (includes financial data fetching + LLM analysis)
- **Concurrent requests**: Supported (FastAPI is async)

## Support

For issues or questions, check:
- Interactive docs: `/docs`
- Health endpoint: `/health`
- Main documentation: `README.md`
