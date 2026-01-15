# System Architecture: Engram-Augmented LLM

## Overview
The system consists of a standard Transformer backbone (e.g., DeepSeek-V3) augmented with **Engram Modules** at specific layers. These modules provide conditional memory access via N-gram hashing.

## High-Level Diagram
```mermaid
graph TD
    Input[Input Tokens] --> Tokenizer[Compressed Tokenizer]
    Tokenizer --> Embed[Token Embeddings]
    Embed --> L0[Layer 0: Transformer Block]
    L0 --> L1[Layer 1: Engram Block]
    L1 --> L2[Layer 2: Transformer Block]
    L2 --> L_N[...]
    L_N --> Output[Output Logits]

    subgraph "Engram Block (Layer K)"
        Input_K[Hidden States] --> EngramMod[Engram Module]
        Input_K --> Attn[Attention]
        Input_K --> MoE[Mixture of Experts]
        EngramMod --> Sum1((+))
        Attn --> Sum2((+))
        MoE --> Sum3((+))

        Input_K --> Sum1
        Sum1 --> Sum2
        Sum2 --> Sum3
        Sum3 --> Output_K[Layer Output]
    end
```

## Key Components

### 1. Compressed Tokenizer
- **Purpose:** Reduces the effective vocabulary size for the N-gram lookup to ensure density and efficiency.
- **Mechanism:** Maps original vocabulary tokens to a smaller set of "lookup tokens" based on normalization and frequency.

### 2. Engram Module
- **Purpose:** Retrieves and fuses memory.
- **Location:** Sparsely placed in the network (e.g., Layer 1, 15).
- **Inputs:** `hidden_states`, `input_ids`.
- **Outputs:** Modified `hidden_states`.

### 3. Transformer Backbone
- **Purpose:** Standard processing (Attention, MLP/MoE).
- **Integration:** The Engram output is added as a residual connection *before* or in parallel with standard sub-layers. (Note: Demo adds it at the start of the block).

## Data Flow
1.  **Tokenization:** Text -> `input_ids`.
2.  **Backbone Forward:** `input_ids` passed through layers.
3.  **Engram Activation:** At specified layers, the `input_ids` are used to compute N-gram hashes.
4.  **Retrieval:** Hashes index into `MultiHeadEmbedding`.
5.  **Fusion:** Retrieved embeddings are projected, gated by the current `hidden_states`, and processed by `ShortConv` before being added to the residual stream.
