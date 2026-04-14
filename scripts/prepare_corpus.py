"""
Prepare mid-train corpus for continual pre-training.
Outputs a single Parquet file with columns: text, source, length
"""
import os
import re
import glob
import json


def read_text(path):
    """Read text with robust encoding handling."""
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return f.read()
        except Exception:
            continue
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text, max_chars=2048):
    """
    Split long text into chunks. Try to split at paragraph boundaries.
    If a paragraph is still too long, hard-split at max_chars.
    """
    paragraphs = [p.strip() for p in re.split(r"\n", text) if p.strip()]
    chunks = []
    current = []
    current_len = 0
    for p in paragraphs:
        p_len = len(p)
        if current_len + p_len + 1 <= max_chars:
            current.append(p)
            current_len += p_len + 1
        else:
            if current:
                chunks.append("\n".join(current))
            if p_len > max_chars:
                for i in range(0, p_len, max_chars):
                    chunks.append(p[i:i + max_chars])
                current = []
                current_len = 0
            else:
                current = [p]
                current_len = p_len + 1
    if current:
        chunks.append("\n".join(current))
    return [c for c in chunks if len(c.strip()) > 20]


def save_parquet(table, path):
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(table, path)
    print(f"Saved Parquet: {path} ({table.num_rows} rows)")


def parse_poetry_txt(path):
    """Parse poetry txt where poems are separated by blank lines."""
    content = read_text(path)
    docs = []
    blocks = re.split(r"\n\s*\n", content.strip())
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        blk = re.sub(r"\n\s+", "\n", blk)
        if len(blk) > 10:
            docs.append(blk)
    return docs


def parse_luxun_txt(path):
    """Parse Lu Xun texts by blank-line paragraphs."""
    content = read_text(path)
    lines = content.splitlines()
    docs = []
    current = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                docs.append("\n".join(current).strip())
                current = []
        else:
            current.append(stripped)
    if current:
        docs.append("\n".join(current).strip())
    return [d for d in docs if len(d) > 30]


def parse_mengzi_daxue(path):
    """Mengzi / Daxue: treat each chapter/section as a doc if possible."""
    content = read_text(path)
    parts = re.split(r"(【[^】]+】)", content)
    docs = []
    current_title = ""
    for part in parts:
        if part.startswith("【") and part.endswith("】"):
            current_title = part.strip("【】")
        else:
            text = part.strip()
            if text:
                if current_title:
                    docs.append(f"{current_title}\n{text}")
                else:
                    docs.append(text)
    return docs


def main():
    raw_records = []

    # 1. Lu Xun texts
    for txt_path in sorted(glob.glob("data/luxun/*.txt")):
        source = os.path.basename(txt_path)
        docs = parse_luxun_txt(txt_path)
        print(f"  {source}: {len(docs)} raw docs")
        for doc in docs:
            raw_records.append({"text": doc, "source": f"luxun/{source}"})

    # 2. Poetry texts
    for txt_path in sorted(glob.glob("data/poetry_txt/*.txt")):
        source = os.path.basename(txt_path)
        if source in ("mengzi.txt", "daxue.txt"):
            docs = parse_mengzi_daxue(txt_path)
        else:
            docs = parse_poetry_txt(txt_path)
        print(f"  {source}: {len(docs)} raw docs")
        for doc in docs:
            raw_records.append({"text": doc, "source": f"poetry/{source}"})

    # Uniform chunking for very long documents
    records = []
    for r in raw_records:
        text = r["text"]
        if len(text) > 4096:
            chunks = chunk_text(text, max_chars=2048)
            for c in chunks:
                records.append({"text": c, "source": r["source"], "length": len(c)})
        else:
            records.append({"text": text, "source": r["source"], "length": len(text)})

    print(f"\nTotal documents after chunking: {len(records)}")

    import pyarrow as pa
    texts = [r["text"] for r in records]
    sources = [r["source"] for r in records]
    lengths = [r["length"] for r in records]

    table = pa.table({
        "text": texts,
        "source": sources,
        "length": lengths,
    })

    save_parquet(table, "data/train/corpus.parquet")

    total_chars = sum(lengths)
    avg_len = total_chars / len(lengths) if lengths else 0
    print(f"Total chars: {total_chars:,}")
    print(f"Avg doc length: {avg_len:.1f} chars")
    if lengths:
        print(f"Min/Max length: {min(lengths)} / {max(lengths)}")

    # Distribution by source
    from collections import Counter
    src_counts = Counter(r["source"] for r in records)
    print("\nDocs per source:")
    for src, cnt in sorted(src_counts.items()):
        print(f"  {src}: {cnt}")

    # Write a small sample jsonl for inspection
    sample_path = "data/train/sample_5.jsonl"
    with open(sample_path, "w", encoding="utf-8") as f:
        for r in records[:5]:
            f.write(json.dumps({"text": r["text"][:500], "source": r["source"]}, ensure_ascii=False) + "\n")
    print(f"\nSaved sample: {sample_path}")


if __name__ == "__main__":
    main()
