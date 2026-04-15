import os
import sys
import torch
import torch.nn as nn
import sentencepiece as spm

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model import GPT

device = "cpu"

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load("tokenizer/bangla.model")

# Load data
with open("data/clean/bengali_data_clean.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokens = sp.encode(text)

# Convert to tensor
data = torch.tensor(tokens, dtype=torch.long)

# Model config
model = GPT(
    vocab_size=8000,
    embed_size=256,
    num_layers=4,
    heads=4,
    device=device,
    forward_expansion=4,
    dropout=0.1,
    max_length=128,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss()

seq_length = 128

def get_batch():
    idx = torch.randint(0, len(data) - seq_length - 1, (1,))
    x = data[idx:idx + seq_length].unsqueeze(0)
    y = data[idx + 1:idx + seq_length + 1].unsqueeze(0)
    return x.to(device), y.to(device)

print("Training started...")

for step in range(1500):
    x, y = get_batch()

    logits = model(x)
    loss = criterion(logits.view(-1, 8000), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss.item()}")

os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/model.pt")

print("Training complete. Model saved.")