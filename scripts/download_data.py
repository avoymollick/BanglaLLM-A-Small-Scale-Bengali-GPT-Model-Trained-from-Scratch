import os
import requests
from bs4 import BeautifulSoup

os.makedirs("data/raw", exist_ok=True)

urls = [
    "https://bn.wikipedia.org/wiki/বাংলা_ভাষা",
    "https://bn.wikipedia.org/wiki/বাংলাদেশ",
    "https://bn.wikipedia.org/wiki/ঢাকা",
]

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
}


def get_text(url: str) -> str:
    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")
        paragraphs = soup.find_all("p")

        text_parts = []
        for p in paragraphs:
            txt = p.get_text(strip=True)
            if txt:
                text_parts.append(txt)

        return "\n".join(text_parts)

    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return ""


def main() -> None:
    all_text = []

    for url in urls:
        print(f"Downloading: {url}")
        text = get_text(url)

        if text:
            all_text.append(text)
            all_text.append("\n")
        else:
            all_text.append(f"[FAILED] {url}\n")

    output_path = "data/raw/bengali_data.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_text))

    print(f"Done. Data saved in {output_path}")


if __name__ == "__main__":
    main()