import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from tokenizer import CompressedTokenizer

def main():
    try:
        print("Initializing CompressedTokenizer...")
        # Using a small public model to avoid download issues if DeepSeek-V3 is huge or private
        # But the config says "deepseek-ai/DeepSeek-V3".
        # I'll try to use the one from config, but if it fails I'll fallback.
        # Actually, let's just try the default.
        tokenizer = CompressedTokenizer("deepseek-ai/DeepSeek-V3")

        text = "Only Alexander the Great could tame the horse Bucephalus."
        print(f"Testing text: {text}")

        input_ids = tokenizer.tokenizer(text, return_tensors='pt').input_ids.numpy()[0]
        print(f"Original IDs: {input_ids}")

        compressed_ids = tokenizer(input_ids)
        print(f"Compressed IDs: {compressed_ids}")

        print(f"Vocab size (compressed): {len(tokenizer)}")
        print("✅ Tokenizer verification successful!")

    except Exception as e:
        print(f"❌ Verification failed: {e}")
        # Fallback for testing environment if deepseek model is not accessible
        try:
            print("Retrying with 'gpt2' for environment check...")
            tokenizer = CompressedTokenizer("gpt2")
            print("✅ Tokenizer init with gpt2 successful (Environment is good)")
        except Exception as e2:
            print(f"❌ Environment check failed: {e2}")

if __name__ == "__main__":
    main()
