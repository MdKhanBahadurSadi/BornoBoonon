# Data

| Folder | What |
|---|---|
| `sample/bengali_sample.txt` | Small original Bengali corpus bundled with the repo, so the whole pipeline runs end-to-end on CPU with no download. For demonstration and testing only — a model trained on it only learns these paragraphs. |
| `raw/` | Downloaded corpus (git-ignored). Bengali Wikipedia via `scripts/download_wikipedia.py`. |
| `processed/` | Cleaned 90/5/5 document-level splits + trained tokenizer (git-ignored), made by `scripts/prepare_data.py`. |

## Full corpus (proposal target: 100–200 MB cleaned)

```bash
python scripts/download_wikipedia.py --out data/raw/bnwiki.txt
python scripts/prepare_data.py --input data/raw/bnwiki.txt --out data/processed --vocab-size 8000 --min-chars 300 --sample-percent 15 --max-mb 180
python -m src.train --config configs/default.json --data data/processed --out artifacts/default
```

Bengali Wikipedia text is licensed **CC BY-SA**. If you publish a dataset
or model derived from it, keep the attribution and share-alike terms.
Other openly licensed Bengali text can be added as extra `.txt` files —
`prepare_data.py --input` accepts a folder.
