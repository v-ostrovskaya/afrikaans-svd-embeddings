# Afrikaans Static Word Embeddings

Research on static word embeddings for Afrikaans using singular value decomposition. The project compares semantic representations and prepares raw left singular vectors for further research on language geometry.

**Models:** [Hugging Face](https://huggingface.co/v-ostrovskaya/afrikaans-svd-embeddings)  
**Methods:** [METHODS.md](METHODS.md)  
**Data and references:** [DATA_SOURCES.md](DATA_SOURCES.md)  
**Detailed evaluation:** [MODEL_CARD.md](MODEL_CARD.md)

## Corpus

The corpus uses the Afrikaans subset (`afr_Latn`) of FineWeb-2, including records identified as Wikipedia articles by URL. It contains 227,202 documents after deduplication and 148,536,422 tokens after lemmatization with Stanza and initial cleaning. Further vocabulary filtering, lemma corrections and template masking during matrix construction yield 147,971 vocabulary entries for the final PPMI and entropy models and 120,239,216 eligible context tokens. The earlier TF-IDF baseline has its own 150,000-entry vocabulary.

## Models

| Model | Dimensions | Purpose |
|---|---:|---|
| PPMI SVD semantic | 1000 | Lexical semantics |
| PPMI SVD compact | 400 | Smaller lexical representation |
| Document entropy SVD | 5, 10, 15, 50 | Raw U for geometry |
| Document entropy SVD | 200 | Sentence relatedness experiments |
| Document TF-IDF SVD | 200 | Classical baseline |

The entropy weighting adapts [A Language and Its Dimensions](https://doi.org/10.1155/2024/8863360). The final PPMI development grid contains 80 configurations, including variants that share a decomposition. The earlier locally trained fastText model is not included in this SVD release. The external reference is the official pretrained `cc.af.300.vec.gz` model.

## Evaluation

| Model | Synonym MRR (dev) | Country-capital MRR (dev) | SemRel dev Spearman | SemRel test Spearman |
|---|---:|---:|---:|---:|
| PPMI 1000 | 0.13470 | 0.23095 | 0.66312 | 0.65813 |
| PPMI 400 | 0.10682 | 0.31269 | 0.62370 | Not evaluated |
| Entropy 200 | 0.03787 | Not evaluated | 0.71451 | Not evaluated |
| Official fastText 300 | 0.09685 | 0.30453 | 0.59671 | 0.54624 |
| Lexical overlap | Not applicable | Not applicable | 0.70961 | 0.72423 |

The final matched comparison uses 96,852 words. The PPMI 1000 model was selected before accessing the SemRel test split. Its paired test Spearman difference against fastText is 0.11189 (95% cluster bootstrap CI [0.06335, 0.16254]). Lexical overlap performs better on the test split. Entropy models were evaluated on development data only. These results do not establish superiority across all tasks.

## Repository contents

| Path | Contents |
|---|---|
| `notebooks/` | Historical preprocessing, training, evaluation and entropy recovery code |
| `evaluation/` | Aggregate evaluation tables and selection protocol |
| `figures/` | Figures generated from saved metrics |
| `load_embeddings.py` | NumPy loading and cosine nearest neighbors |
| `release_tools.py` | Export and verification of existing saved models |
| `selection_figures.py` | Figures and selection from aggregate results |
| `MODEL_CARD.md` | Detailed original model release documentation |

## Using the models

Install the release utilities:

```bash
pip install -r requirements.txt
```

Download only one model directory and use its own vocabulary:

```python
from huggingface_hub import snapshot_download
from pathlib import Path
from load_embeddings import load, nearest

root = Path(snapshot_download(
    "v-ostrovskaya/afrikaans-svd-embeddings",
    allow_patterns=["models/ppmi_compact_400/*"],
))
words, vectors = load(root / "models/ppmi_compact_400")
print(nearest("hond", words, vectors, k=10))
```

For geometry, load `models/document_entropy` with the desired filename, for example `embeddings_U_10d.npy`, and leave `cosine=False` to preserve raw U. Use authorized access where required.

## Corpus and reproducibility

The original deduplicated JSONL archive, lemmatized document text and initially cleaned document text are retained separately. Each line in the processed text corresponds to a document. The final matrix construction also applies filtering and masking that are not fully materialized in a separate text corpus. See [METHODS.md](METHODS.md) and [notebooks/README.md](notebooks/README.md).

The notebooks are historical research code, not an independently verified turnkey pipeline. They depend on the original corpus, intermediate files, Google Colab and their original environment. A full rerun from the upstream data has not been verified. The rank 300 entropy decomposition was recovered from the original weighted matrix with the recorded parameters; recovered arrays are not bitwise identical, and re-evaluation is recorded separately. No downstream geometric study has yet been completed.

## Attribution and access

This work contains information from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), made available under the [ODC Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). See [DATA_SOURCES.md](DATA_SOURCES.md) for scientific references, third-party terms and limitations. Raw and processed texts, model arrays and reference weights are not bundled in this repository. No project-wide reuse license is assigned pending confirmation of distribution rights.
