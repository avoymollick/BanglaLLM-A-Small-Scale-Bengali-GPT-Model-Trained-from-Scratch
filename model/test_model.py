import torch
from model import GPT

device = "cpu"

model = GPT(
    vocab_size=8000,
    embed_size=256,
    num_layers=4,
    heads=4,
    device=device,
    forward_expansion=4,
    dropout=0.1,
    max_length=128,
)

x = torch.randint(0, 8000, (2, 128)).to(device)
out = model(x)

print("Output shape:", out.shape)