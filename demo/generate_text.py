import os
import sys
import torch
import torch.nn.functional as F
import sentencepiece as spm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model import GPT

device = "cpu"

sp = spm.SentencePieceProcessor()
sp.load("tokenizer/bangla.model")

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

model.load_state_dict(torch.load("checkpoints/model.pt", map_location=device))
model.eval()


def generate(prompt, max_new_tokens=30, temperature=0.8, top_k=20):
    token_ids = sp.encode(prompt)
    token_ids = token_ids[:100]

    x = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -128:] if x.size(1) > 128 else x

        with torch.no_grad():
            logits = model(x_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                values, indices = torch.topk(logits, top_k)
                filtered_logits = torch.full_like(logits, float("-inf"))
                filtered_logits.scatter_(1, indices, values)
                logits = filtered_logits

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        x = torch.cat([x, next_token], dim=1)

    output_ids = x[0].tolist()
    return sp.decode(output_ids)


if __name__ == "__main__":
    prompt = "ঢাকা শহর"
    output = generate(prompt)

    print("Prompt:", prompt)
    print("Generated Text:")
    print(output)