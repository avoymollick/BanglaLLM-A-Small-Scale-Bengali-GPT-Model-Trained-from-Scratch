import os
import re
import unicodedata

INPUT_FILE = "data/raw/bengali_data.txt"
OUTPUT_FILE = "data/clean/bengali_data_clean.txt"

os.makedirs("data/clean", exist_ok=True)


def is_mostly_bengali(text: str, threshold: float = 0.40) -> bool:
    bengali_chars = 0
    total_chars = 0

    for ch in text:
        if ch.strip():
            total_chars += 1
            if "\u0980" <= ch <= "\u09FF":
                bengali_chars += 1

    if total_chars == 0:
        return False

    return (bengali_chars / total_chars) >= threshold


def clean_line(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^)]*edit[^)]*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    if not os.path.exists(INPUT_FILE):
        print(f"Input file not found: {INPUT_FILE}")
        return

    kept = 0
    skipped = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as fin, open(
        OUTPUT_FILE, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = clean_line(line)

            if not line:
                skipped += 1
                continue

            if len(line) < 20:
                skipped += 1
                continue

            if not is_mostly_bengali(line):
                skipped += 1
                continue

            fout.write(line + "\n")
            kept += 1

    print(f"Cleaning complete.")
    print(f"Kept lines   : {kept}")
    print(f"Skipped lines: {skipped}")
    print(f"Saved file   : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()