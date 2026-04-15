import sentencepiece as spm
import os

os.makedirs("tokenizer", exist_ok=True)

input_file = "data/clean/bengali_data_clean.txt"

spm.SentencePieceTrainer.train(
    input=input_file,
    model_prefix="tokenizer/bangla",
    vocab_size=8000,
    model_type="bpe",
    character_coverage=0.9995
)

print("Tokenizer training completed.")