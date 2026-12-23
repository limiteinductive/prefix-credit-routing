#!/usr/bin/env python3
"""Count documents per packed MATH-500 row in the Qwen3-30B-A3B retrofit evaluation.

Replicates the packing used for the zero-shot retrofit (each problem becomes
"Problem:\\n{problem}\\n\\nSolution:\\n{solution}", wrapped as [bos] + ids + [eos],
concatenated, cut into 2049-token windows that advance by 2048, the first position of
each row forced to a document start; 4 batches of 4 rows). It records how many
documents start in each 2048-token row, which enters the multi-document form of the
window bound in Section 2.

Usage (needs `pip install tokenizers`):
  python paper/tools/count_packed_docs.py <qwen3 tokenizer.json> <MATH-500 test.jsonl> \\
      paper/data/math500_packed_docs.json

Inputs: the public HuggingFaceH4/MATH-500 test split (500 problems, file order) and any
Qwen3 tokenizer.json (the family shares one vocabulary; bos/eos are one token each).
"""

from __future__ import annotations

import json
import sys

from tokenizers import Tokenizer

SEQ_LEN, ROWS_PER_BATCH, N_BATCHES = 2048, 4, 4


def main(tok_path: str, data_path: str, out_path: str) -> None:
    tok = Tokenizer.from_file(tok_path)
    items = [json.loads(line) for line in open(data_path, encoding="utf-8")]
    texts = [f"Problem:\n{it['problem']}\n\nSolution:\n{it['solution']}"
             for it in items if it.get("problem") and it.get("solution")]
    need = ROWS_PER_BATCH * N_BATCHES
    starts: list[bool] = []
    rows: list[int] = []
    for text in texts:
        n = len(tok.encode(text, add_special_tokens=False).ids)
        if n == 0:
            continue
        starts.extend([True] + [False] * (n + 1))       # [bos] + ids + [eos]
        while len(starts) >= SEQ_LEN + 1 and len(rows) < need:
            row = starts[:SEQ_LEN]
            row[0] = True
            rows.append(sum(row))
            starts = starts[SEQ_LEN:]
        if len(rows) >= need:
            break
    batches = [rows[i:i + ROWS_PER_BATCH] for i in range(0, need, ROWS_PER_BATCH)]
    out = {
        "source": "HuggingFaceH4/MATH-500 test split, Qwen3 tokenizer, packing of the retrofit evaluation",
        "seq_len": SEQ_LEN,
        "rows_per_batch": ROWS_PER_BATCH,
        "docs_per_row": rows,
        "docs_per_batch_mean": [sum(b) / len(b) for b in batches],
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
