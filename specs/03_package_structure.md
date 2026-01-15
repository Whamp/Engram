# Package Structure: @engram/core

Following the monorepo structure, the implementation will be contained in a dedicated package.

## Directory Layout
```
packages/engram/
├── package.json          # Dependency management (if JS/TS) or pyproject.toml
├── src/
│   ├── config.py         # Configuration dataclasses
│   ├── tokenizer.py      # CompressedTokenizer
│   ├── hashing.py        # NgramHashMapping
│   ├── model.py          # Engram, ShortConv, MultiHeadEmbedding
│   └── utils.py          # Helper functions (primes, masking)
├── tests/
│   ├── test_hashing.py   # Unit tests for hashing logic
│   ├── test_model.py     # Forward pass validation
│   └── test_integration.py
└── README.md
```

## Classes

### `src/config.py`
- `EngramConfig`
- `BackBoneConfig`

### `src/tokenizer.py`
- `class CompressedTokenizer`
    - `__init__(tokenizer_name_or_path)`
    - `_build_lookup_table()`
    - `__call__(input_ids)`

### `src/hashing.py`
- `class NgramHashMapping`
    - `calculate_vocab_size_across_layers()`
    - `hash(input_ids)`

### `src/model.py`
- `class ShortConv(nn.Module)`
- `class MultiHeadEmbedding(nn.Module)`
- `class Engram(nn.Module)`
- `class EngramLayer(nn.Module)` (Wrapper for easy injection)
