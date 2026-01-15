import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from hashing import NgramHashMapping
from config import EngramConfig

def main():
    try:
        print("Initializing NgramHashMapping...")
        cfg = EngramConfig()

        mapping = NgramHashMapping(
            engram_vocab_size=cfg.engram_vocab_size,
            max_ngram_size=cfg.max_ngram_size,
            n_embed_per_ngram=cfg.n_embed_per_ngram,
            n_head_per_ngram=cfg.n_head_per_ngram,
            layer_ids=cfg.layer_ids,
            tokenizer_name_or_path=cfg.tokenizer_name_or_path,
            pad_id=cfg.pad_id,
            seed=cfg.seed,
        )

        print("Mapping initialized.")
        print(f"Layer multipliers keys: {mapping.layer_multipliers.keys()}")
        print(f"Vocab sizes (primes): {mapping.vocab_size_across_layers}")

        # Test input
        B, T = 2, 10
        input_ids = np.random.randint(0, 1000, size=(B, T))
        print(f"Input shape: {input_ids.shape}")

        hashes = mapping.hash(input_ids)

        for layer_id in cfg.layer_ids:
            h = hashes[layer_id]
            print(f"Layer {layer_id} hash shape: {h.shape}")
            # Expected shape: (B, T, Total_Heads)
            # Total heads = (max_ngram - 1) * n_head_per_ngram
            # For max_ngram=3, heads = 2 * 8 = 16
            expected_heads = (cfg.max_ngram_size - 1) * cfg.n_head_per_ngram
            assert h.shape == (B, T, expected_heads), f"Expected shape {(B, T, expected_heads)}, got {h.shape}"

        print("✅ Hashing verification successful!")

    except Exception as e:
        print(f"❌ Verification failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
