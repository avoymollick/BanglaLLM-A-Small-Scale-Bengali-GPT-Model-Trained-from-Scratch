PROJECT: BanglaLLM – Bengali Language Model

DESCRIPTION:
This project implements a custom GPT-style language model trained on Bengali text data.

FEATURES:
- Custom tokenizer using SentencePiece
- Transformer-based GPT model
- Training pipeline from scratch
- Bengali text generation
- Interactive demo using Gradio

HOW TO RUN:

1. Activate environment:
   venv311\Scripts\activate

2. Run training:
   python training\train.py

3. Run demo:
   python demo\app.py

DATA:
~50MB Bengali dataset used.

LIMITATIONS:
- Limited training time
- Small dataset
- Some repetition in output

FUTURE WORK:
- Train on larger dataset
- Use GPU training
- Improve model size and architecture