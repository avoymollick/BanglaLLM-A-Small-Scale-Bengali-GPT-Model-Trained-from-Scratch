import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("tokenizer/bangla.model")

text = "বাংলা ভাষা একটি সুন্দর ভাষা"
tokens = sp.encode(text, out_type=str)

print("Input:", text)
print("Tokens:", tokens)