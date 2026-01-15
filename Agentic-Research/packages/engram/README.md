# Engram Core

This package contains the implementation of the Engram module for conditional memory in Large Language Models.

## Installation
```bash
pip install -e .
```

## Usage
See `tests/test_full_flow.py` for a complete example of how to integrate the Engram module into a Transformer backbone.

## Components
- **CompressedTokenizer**: Reduces vocabulary size for efficient lookup.
- **NgramHashMapping**: Maps token sequences to memory indices using hashing.
- **Engram**: The main module containing the memory and fusion logic.
