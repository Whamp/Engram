import sys
import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))

from config import EngramConfig, BackBoneConfig
from model import Engram

class TransformerBlock(nn.Module):
    def __init__(self, layer_id, engram_cfg, backbone_cfg):
        super().__init__()
        self.attn = lambda x:x
        self.moe  = lambda x:x
        self.engram = None
        if layer_id in engram_cfg.layer_ids:
            print(f"Initializing Engram at layer {layer_id}")
            self.engram = Engram(layer_id=layer_id, engram_config=engram_cfg, backbone_config=backbone_cfg)

    def forward(self, input_ids, hidden_states):
        if self.engram is not None:
            hidden_states = self.engram(hidden_states=hidden_states, input_ids=input_ids) + hidden_states
        hidden_states = self.attn(hidden_states) + hidden_states
        hidden_states = self.moe(hidden_states) + hidden_states
        return hidden_states

def test_full_flow():
    print("Setting up configs...")
    engram_cfg = EngramConfig()
    backbone_config = BackBoneConfig()

    # Override num_layers for speed in test
    backbone_config.num_layers = 16
    engram_cfg.layer_ids = [1, 15]

    print("Building Mock LLM...")
    LLM = nn.ModuleList([
        nn.Embedding(backbone_config.vocab_size, backbone_config.hidden_size),
        *[TransformerBlock(layer_id=layer_id, engram_cfg=engram_cfg, backbone_cfg=backbone_config)
          for layer_id in range(backbone_config.num_layers)],
        nn.Linear(backbone_config.hidden_size, backbone_config.vocab_size)
    ])

    text = "Only Alexander the Great could tame the horse Bucephalus."
    print(f"Tokenizing text: {text}")
    tokenizer = AutoTokenizer.from_pretrained(engram_cfg.tokenizer_name_or_path, trust_remote_code=True)
    input_ids = tokenizer(text, return_tensors='pt').input_ids

    B, L = input_ids.shape
    print(f"Input shape: {B, L}")

    output = None
    hidden_states = None

    print("Running forward pass...")
    # Manual forward loop to simulate backbone
    embedding_layer = LLM[0]
    blocks = LLM[1:-1]
    final_layer = LLM[-1]

    hidden_states = embedding_layer(input_ids)
    # mock hyper-connection expansion
    hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, backbone_config.hc_mult, -1)

    for idx, layer in enumerate(blocks):
        # layer is TransformerBlock
        hidden_states = layer(input_ids=input_ids, hidden_states=hidden_states)

    # mock hyper-connection reduction
    hidden_states = hidden_states[:,:,0,:]
    output = final_layer(hidden_states)

    print("✅ Forward Complete!")
    print(f"Output shape: {output.shape}")
    assert output.shape == (B, L, backbone_config.vocab_size)

if __name__ == "__main__":
    test_full_flow()
