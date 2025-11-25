"""
Visual flow diagram for the Ensemble Stock Scoring System.
Run this to see the complete scoring flow.
"""

def print_flow_diagram():
    """Print ASCII diagram of the scoring system flow."""
    
    diagram = """
╔══════════════════════════════════════════════════════════════════════════╗
║                   ENSEMBLE STOCK SCORING SYSTEM                          ║
║                        Complete Flow Diagram                             ║
╚══════════════════════════════════════════════════════════════════════════╝

┌──────────────────────────────────────────────────────────────────────────┐
│                            INPUT STAGE                                   │
└──────────────────────────────────────────────────────────────────────────┘

        ┌─────────────────────┐         ┌─────────────────────┐
        │  Annual Report PDF  │         │   Stock Ticker      │
        │  (1+ years data)    │         │   (e.g., AAPL.NS)   │
        └──────────┬──────────┘         └──────────┬──────────┘
                   │                               │
                   v                               v
        ┌─────────────────────┐         ┌─────────────────────┐
        │   FinRAG System     │         │     yfinance        │
        │  • Load PDF         │         │  • Fetch ratios     │
        │  • Filter content   │         │  • Get prices       │
        │  • Build RAPTOR     │         │  • Analyst data     │
        └──────────┬──────────┘         └──────────┬──────────┘
                   │                               │
                   └───────────┬───────────────────┘
                               │
                               v

┌──────────────────────────────────────────────────────────────────────────┐
│                         SCORING COMPONENTS                               │
└──────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 1. SENTIMENT ANALYSIS (25%)                                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   Query 1: Revenue & Growth → RAG → Sentiment(-1 to +1) × Weight(0.25) │
│   Query 2: Profitability    → RAG → Sentiment(-1 to +1) × Weight(0.20) │
│   Query 3: Risk Factors     → RAG → Sentiment(-1 to +1) × Weight(0.15) │
│   Query 4: Strategy         → RAG → Sentiment(-1 to +1) × Weight(0.15) │
│   Query 5: Market Position  → RAG → Sentiment(-1 to +1) × Weight(0.10) │
│   Query 6: Financial Health → RAG → Sentiment(-1 to +1) × Weight(0.10) │
│   Query 7: Governance       → RAG → Sentiment(-1 to +1) × Weight(0.05) │
│                                                                          │
│   → Weighted Sum × Retrieval Confidence → Score (0-100)                 │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. YEAR-OVER-YEAR TRENDS (20%)                                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   yfinance Data:                 RAG Query:                             │
│   ├─ Revenue Growth (%)          "What are revenue/profit trends        │
│   └─ Earnings Growth (%)          over past years?"                     │
│                                                                          │
│   Base Score = 50                                                       │
│   + Revenue Growth Impact                                               │
│   + Earnings Growth Impact                                              │
│   + Trend Text Analysis                                                 │
│                                                                          │
│   → Score (0-100)                                                       │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. RISK-ADJUSTED SCORE (20%)                                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   RAG Query: "What are key risks and challenges?"                       │
│                                                                          │
│   Base Score = Sentiment Score                                          │
│                                                                          │
│   Risk Analysis:                                                        │
│   ├─ Count high-severity risks    → -5 points each                     │
│   ├─ Count medium-severity risks  → -2 points each                     │
│   └─ Count low-severity risks     → +2 points each                     │
│                                                                          │
│   → Adjusted Score (0-100)                                              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. QUANTITATIVE METRICS (20%)                                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   yfinance → 40+ Financial Metrics                                      │
│                                                                          │
│   Category 1: Valuation (20%)                                           │
│   ├─ PE Ratio        → Score based on threshold                        │
│   ├─ PEG Ratio       → Score based on threshold                        │
│   └─ Price-to-Book   → Score based on threshold                        │
│                                                                          │
│   Category 2: Profitability (25%)                                       │
│   ├─ Profit Margin   → Score based on threshold                        │
│   ├─ Operating Margin → Score based on threshold                        │
│   ├─ ROE             → Score based on threshold                        │
│   └─ ROA             → Score based on threshold                        │
│                                                                          │
│   Category 3: Growth (25%)                                              │
│   ├─ Revenue Growth  → Score based on threshold                        │
│   └─ Earnings Growth → Score based on threshold                        │
│                                                                          │
│   Category 4: Financial Health (15%)                                    │
│   ├─ Debt-to-Equity  → Score based on threshold                        │
│   ├─ Current Ratio   → Score based on threshold                        │
│   └─ Free Cash Flow  → Score based on threshold                        │
│                                                                          │
│   Category 5: Momentum (15%)                                            │
│   ├─ Price Changes   → Score based on trends                           │
│   ├─ Analyst Ratings → Score based on recommendations                   │
│   └─ Target Price    → Score based on upside                           │
│                                                                          │
│   → Weighted Average → Score (0-100)                                    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. LLM JUDGE ASSESSMENT (15%)                                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   RAG Query: "Comprehensive company overview"                           │
│   (retrieval_method='collapsed_tree', top_k=15)                         │
│                                                                          │
│   Prompt to GPT-4:                                                      │
│   ├─ Annual report analysis                                             │
│   ├─ Quantitative metrics                                               │
│   ├─ Preliminary scores                                                 │
│   └─ Request: Final score 0-100                                         │
│                                                                          │
│   → LLM Response → Extract Score (0-100)                                │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v

┌──────────────────────────────────────────────────────────────────────────┐
│                        ENSEMBLE AGGREGATION                              │
└──────────────────────────────────────────────────────────────────────────┘

    Final Score = Sentiment(25%) + YoY(20%) + Risk(20%) + Quant(20%) + LLM(15%)
                         ↓
              ┌─────────────────────┐
              │   Final Score       │
              │   (0-100)           │
              └──────────┬──────────┘
                         │
                         v
              ┌─────────────────────┐
              │   Direction         │
              │  • ≥65: Bullish    │
              │  • 45-64: Neutral   │
              │  • <45: Bearish    │
              └──────────┬──────────┘
                         │
                         v
              ┌─────────────────────┐
              │   Confidence        │
              │  = Agreement Score  │
              │  + Data Quality     │
              │  + Sentiment Conf   │
              └──────────┬──────────┘
                         │
                         v

┌──────────────────────────────────────────────────────────────────────────┐
│                            OUTPUT STAGE                                  │
└──────────────────────────────────────────────────────────────────────────┘

                    ┌──────────────────────┐
                    │  ScoringResult       │
                    ├──────────────────────┤
                    │ • score: 0-100       │
                    │ • direction: str     │
                    │ • confidence: 0-100  │
                    │ • component_scores   │
                    │ • key_drivers[]      │
                    │ • risk_factors[]     │
                    │ • breakdown{}        │
                    │ • metadata{}         │
                    └──────────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
                v             v             v
        ┌──────────┐  ┌──────────┐  ┌──────────┐
        │   JSON   │  │  Print   │  │  Dict    │
        │   File   │  │  Display │  │  Object  │
        └──────────┘  └──────────┘  └──────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                        INVESTMENT DECISION                               │
└──────────────────────────────────────────────────────────────────────────┘

    Score ≥ 65 + Confidence > 70%  →  🟢 STRONG BUY
    Score ≥ 65 + Confidence ≤ 70%  →  🟢 BUY
    Score 50-64                     →  🟡 HOLD (Slight Positive)
    Score 45-49                     →  🟡 HOLD
    Score 30-44                     →  🔴 SELL
    Score < 30 + Confidence > 70%   →  🔴 STRONG SELL

═══════════════════════════════════════════════════════════════════════════

KEY FEATURES:
✓ Combines qualitative (RAG) + quantitative (yfinance) analysis
✓ 5 independent scoring methods reduce bias
✓ Confidence scoring indicates reliability
✓ Full transparency - every component is accessible
✓ Configurable weights for different strategies
✓ Works with filtered parsing (60% cost savings)
✓ 2-5 minutes per company
✓ Clear buy/hold/sell recommendations

═══════════════════════════════════════════════════════════════════════════
"""
    
    print(diagram)


if __name__ == "__main__":
    print_flow_diagram()
