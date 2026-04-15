import os
import sys
import torch
import gradio as gr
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


def generate_text(prompt):
    if not prompt.strip():
        return "Please enter Bengali text."

    token_ids = sp.encode(prompt)
    x = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(30):
        x_cond = x[:, -128:] if x.size(1) > 128 else x

        with torch.no_grad():
            logits = model(x_cond)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        x = torch.cat([x, next_token], dim=1)

    return sp.decode(x[0].tolist())


demo = gr.Interface(
    fn=generate_text,
    inputs=gr.Textbox(label="Enter Bengali Prompt"),
    outputs=gr.Textbox(label="Generated Text"),
    title="BanglaLLM Demo",
    description="Bengali Text Generation using Custom GPT Model"
)

demo.launch()