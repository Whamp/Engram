# Component Specifications: Engram Module

## 1. NgramHashMapping
Responsible for converting a sequence of token IDs into memory indices.

### Inputs
- `input_ids`: Tensor of shape `(B, T)`

### Configuration
- `engram_vocab_size`: List of integers defining the memory size for each N-gram order.
- `max_ngram_size`: Maximum N (e.g., 3 for trigrams).
- `n_head_per_ngram`: Number of independent hash functions (heads) per N-gram.
- `layer_ids`: Layers where this module is active.
- `seed`: Random seed for hash coefficients.

### Logic
1.  **Compression:** `input_ids` are mapped to a compressed space using `CompressedTokenizer`.
2.  **Shifting:** Create shifted versions of `input_ids` for window sizes 2 to `max_ngram_size`.
3.  **Hashing:**
    For each N (from 2 to max):
    - Compute a rolling hash: `mix = XOR(token[i] * mult[i])`.
    - `mult[i]` are random integers derived from the `seed` and `layer_id`.
    - Compute `n_head_per_ngram` distinct hashes by taking `mix % prime_number`.
    - `prime_number` is chosen such that it's close to `engram_vocab_size` for that head.
4.  **Output:** A tensor of indices `(B, T, Total_Heads)`.

## 2. MultiHeadEmbedding
A single large embedding table that handles lookups for all N-gram heads.

### Inputs
- `indices`: Tensor `(B, T, Total_Heads)`

### Configuration
- `list_of_N`: List of vocabulary sizes (prime numbers) for each head.
- `D`: Embedding dimension per head (`n_embed_per_ngram / n_head_per_ngram`).

### Logic
1.  **Offsetting:** Since all heads share one physical table, add pre-computed offsets to the indices of each head so they point to their respective regions in the table.
2.  **Lookup:** `nn.Embedding` lookup.
3.  **Output:** `(B, T, Total_Heads, D)`.

## 3. Gating and Fusion
Fuses the retrieved memory with the backbone hidden states.

### Inputs
- `retrieved_memory`: `(B, T, Total_Heads, D)` -> flattened to `(B, T, N_Embed_Total)`
- `hidden_states`: `(B, T, HC_MULT, Hidden_Dim)` (Assuming Hyper-Connections) or `(B, T, Hidden_Dim)`

### Logic
1.  **Projection:**
    - `Value`: Project `retrieved_memory` to `Hidden_Dim`.
    - `Key`: Project `retrieved_memory` to `Hidden_Dim` (multiple heads if HC is used).
2.  **Gating:**
    - `Query`: Derived from `hidden_states`.
    - `Gate = Sigmoid(Similarity(Query, Key))`.
3.  **Combination:**
    - `Weighted_Value = Gate * Value`.

## 4. ShortConv
Applies local smoothing to the retrieved memory.

### Logic
1.  **Convolution:** 1D Convolution over the time dimension `T`.
    - `Kernel Size`: Configurable (e.g., 4).
    - `Dilation`: Equal to `max_ngram_size` (to aggregate context).
2.  **Normalization:** RMSNorm applied to chunks.
3.  **Activation:** SiLU.
4.  **Residual:** `Output = Weighted_Value + ShortConv(Weighted_Value)`.

## 5. Integration
The final output is added to the backbone's `hidden_states`.
