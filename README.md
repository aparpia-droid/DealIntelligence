# Deal Intelligence AI
Deal Intelligence & Negotiation Assistant

## Overview
Deal Intelligence AI is a deterministic deal analysis engine combined with an LLM-powered negotiation assistant.  
It evaluates luxury trade deals using capital drag, failure risk, and margin structure to produce risk-adjusted earnings and negotiation guidance.

## Core Features
- Deterministic risk-adjusted earnings engine (no LLM math)
- Monte Carlo simulation for tail-risk detection
- Capital cost of delay modeling
- Failure probability adjustment based on tannery reliability
- Break-even threshold computation
- Lever ranking (normalized per concession unit)
- Combined stress testing (failure + delay)
- Structured negotiation assistant powered by Groq Llama 3.3 70B

## Architecture
- Python + NumPy deterministic engine
- Streamlit UI
- Groq LLM integration for reasoning and negotiation framing
- Prompt contract enforcement to prevent hallucinated calculations

## Run Locally
```bash
pip install -r requirements.txt
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
# Add your GROQ_API_KEY to secrets.toml
streamlit run app.py