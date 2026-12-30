# BornoBoonon evaluation

- Checkpoint: `artifacts/tiny/best.pt`
- Parameters: 936,192 | Vocab: 1024
- Test tokens: 292 | Test bytes: 1,474

| Model | Loss | Perplexity | Bits/byte |
|---|---|---|---|
| Transformer | 3.8191 | 45.56 | 1.092 |
| Trigram baseline | - | 367.72 | - |

## Generated samples

**Prompt:** বাংলা ভাষা

> বাংলা ভাষা ক্বর চিয়ে ভী সিভ�। নো এই পতিছে গিদের এই বাঙল পৃঙ�্র যায়।

**Prompt:** বাংলাদেশ নদীমাতৃক দেশ।

> বাংলাদেশ নদীমাতৃক দেশ। কার যায়, এই ভী সীী করে। নোনোত পতিছে গিজ

**Prompt:** খুলনা শহরে

> খুলনা শহরে কার যায়, এই ভী সীীশোোন বত পতিছে গিজ

**Prompt:** বিজ্ঞান আমাদের

> বিজ্ঞান আমাদের ক্বর চিয়ে ভী সিভ�। নো এই পতিছে গিদের এই বাঙল পৃঙ�্র যায়।
