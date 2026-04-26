import sys, io
import pdfplumber

def debug(pdf_path: str):
    with pdfplumber.open(pdf_path) as pdf:
        print(f"\nTotal pages: {len(pdf.pages)}\n{'='*60}")
        for i, page in enumerate(pdf.pages[:5]):   # first 5 pages
            print(f"\n--- PAGE {i+1} ---")

            # Test 1: extract_tables
            tables = page.extract_tables()
            print(f"  extract_tables() found: {len(tables)} table(s)")
            for t_idx, table in enumerate(tables[:2]):
                print(f"  Table {t_idx+1} rows:")
                for row in table[:5]:
                    print(f"    {row}")

            # Test 2: extract_words with coordinates
            words = page.extract_words(x_tolerance=5, y_tolerance=5)
            print(f"  extract_words() found: {len(words)} words")
            if words:
                print(f"  First 5 words: {[(w['text'], round(w['top'])) for w in words[:5]]}")

            # Test 3: plain text lines
            txt = page.extract_text() or ""
            lines = [l for l in txt.splitlines() if l.strip()]
            print(f"  extract_text() lines: {len(lines)}")
            for line in lines[:10]:
                print(f"    | {line}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else input("PDF path: ").strip().strip('"')
    debug(path)
