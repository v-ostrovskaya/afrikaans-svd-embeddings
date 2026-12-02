---
language:
- af
tags:
- afrikaans
- word-embeddings
- static-embeddings
- svd
- ppmi
- distributional-semantics
datasets:
- HuggingFaceFW/fineweb-2
---

# Afrikaans Static Word Embeddings

This project develops and evaluates static word embeddings for Afrikaans using Singular Value Decomposition (SVD). Each word in the vocabulary is represented by a numerical vector that captures patterns of its use in a large text corpus. These representations can be used to explore word similarity, lexical relations and the structure of the language.

The project has two main objectives. The first is to study how corpus preprocessing, matrix construction, weighting and dimensionality affect the semantic quality of Afrikaans word embeddings. The second is to prepare representations for further research on the geometry and intrinsic dimensionality of language, using an entropy weighting method adapted from [Gromov et al. (2024)](https://doi.org/10.1155/2024/8863360).

The collection includes PPMI SVD models for semantic analysis, entropy SVD representations for geometric research and a TF-IDF SVD baseline. Semantic quality is evaluated using lexical relations, geographical analogies and sentence relatedness, with official pretrained Afrikaans fastText vectors as an external reference. The models are intended for linguistic and NLP research. They represent individual vocabulary entries rather than words in context.

*Release status: research release candidate, December 2026. Public distribution and licensing are pending confirmation by the relevant rights holders.*

## Data

The corpus is based on [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`afr_Latn`) and contains records identified as Afrikaans Wikipedia articles by URL. It is not a complete Wikipedia dump. The exact upstream revision and provenance of individual records must be retained for reproducibility. See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution and restrictions.

| Stage | Count |
|---|---:|
| Documents before deduplication | 227,426 |
| Documents after deduplication | 227,202 |
| Wikipedia article documents retained | 7,803 |
| Other retained documents | 219,399 |
| Whitespace-delimited words in retained raw records | 149,843,160 |
| Tokens after lemmatization | 148,889,853 |
| Tokens after initial token cleaning | 148,536,422 |
| Tokens eligible for final context counts after further filtering, mappings and template masking | 120,239,216 |
| Final PPMI/entropy training vocabulary | 147,971 |

Wikipedia records constitute 3.43% of the retained documents, not necessarily the same proportion of tokens. The final filtering and masking were applied during matrix construction; the initially cleaned text file is not identical to the final context representation.

## Experimental design

The pipeline uses document deduplication, Unicode and apostrophe normalization, tokenization, POS tagging and lemmatization with Stanza 1.15.0, numeric normalization, vocabulary filtering, ten targeted lemma and encoding mappings, and masking of recurring web templates. The mappings affected 57,208 token occurrences in the recorded cleaning run. A 5,000 document pilot compared lemmas and surface forms.

Experiments covered count, LogTF, TF-IDF and LogEntropy document weighting; document, 100 token segment and local word contexts; PPMI windows of 2, 5, 10 and 15 across experimental stages; dimensions from 5 to 1000; spectral scaling; centering and All-but-the-Top; hybrid document and context representations; and normalized entropy weighting. The final cleaned PPMI grid contains 80 configurations, including representations derived from shared decompositions. Of these, 16 exceeded the matched fastText reference on both synonym and country-capital MRR; this is a development result.

## Model inventory

The following inventory describes the intended export package, not a claim that the files are already publicly available.

| Directory | Dimensions | Representation | Intended use |
|---|---:|---|---|
| `models/ppmi_semantic_1000/` | 1000 | L2-normalized approximate U, window 10 | Lexical similarity; primary PPMI model |
| `models/ppmi_compact_400/` | 400 | L2-normalized approximate U, window 15 | Smaller lexical representation |
| `models/document_entropy/` | 5, 10, 15, 50, 200 | Raw U, no row normalization | Low-dimensional geometry; document semantics at 200d |
| `models/document_tfidf_200/` | 200 | Row-normalized term vectors V Sigma | Classical document baseline |

The PPMI semantic model is derived from a rank-1000 decomposition. The compact model uses the first 400 components of a separate rank-600 decomposition. Entropy models at 5, 10, 15 and 50 dimensions come from the same rank-50 decomposition; the 200-dimensional model uses the first 200 columns of a separate rank-300 decomposition. The TF-IDF baseline was trained at an earlier cleaning stage with a 150,000-word vocabulary. Its row order must not be interchanged with the final 147,971-word vocabulary. Each exported model directory has its own vocabulary and metadata.

See [METHODS.md](METHODS.md) for weighting equations, preprocessing and approximation details. The export format is float32 NumPy arrays with one row per UTF-8 vocabulary line in exactly the same order. No row normalization is applied to stored entropy U vectors; cosine-based usage may normalize temporary copies only.

## Evaluation

### Lexical retrieval and development benchmarks

Country-capital analogies were derived from [Wikidata](https://www.wikidata.org/) and lexical relations (synonyms, antonyms, hypernyms and hyponyms) from [Kaikki](https://kaikki.org/dictionary/Afrikaans/index.html). Frequency matched control words and nearest neighbor, anisotropy and hubness diagnostics were also used. A common candidate vocabulary of 96,852 words was used for the final matched comparison (8,742 analogy queries, 999 lexical queries, of which 866 are synonym queries). The official [Afrikaans fastText crawl vectors](https://fasttext.cc/docs/en/crawl-vectors.html) (`cc.af.300.vec.gz`, 300 dimensions), trained on Common Crawl and Wikipedia, serve as an external reference. MRR denotes mean reciprocal rank; Hit@10 denotes the fraction of target ranks at most ten. All these lexical/analogy tasks were used during development, so they are not independent test data.

| Model | Synonym MRR | Synonym Hit@10 | Country-capital MRR | SemRel dev Spearman |
|---|---:|---:|---:|---:|
| PPMI-SVD semantic 1000 | 0.13470 | 0.25173 | 0.23095 | 0.66312 |
| PPMI-SVD compact 400 | 0.10682 | 0.20785 | 0.31269 | 0.62370 |
| PPMI-SVD balanced A 1000 | 0.12172 | 0.22979 | 0.29676 | 0.62389 |
| PPMI-SVD balanced B 1000 | 0.11647 | 0.21940 | 0.31328 | 0.60676 |
| PPMI-SVD associative 600 | 0.08113 | 0.14896 | 0.38212 | 0.59203 |
| Entropy-SVD 50 | 0.01914 | 0.04388 | — | 0.66663 |
| Entropy-SVD 100 | 0.03119 | 0.05312 | — | 0.70047 |
| Entropy-SVD 200 | 0.03787 | 0.07737 | — | 0.71451 |
| Entropy-SVD 300 | 0.04077 | 0.07968 | — | 0.71227 |
| fastText 300 | 0.09685 | 0.21132 | 0.30453 | 0.59671 |
| Lexical overlap (Jaccard) | — | — | — | 0.70961 |

A dash indicates a metric not computed in this comparison. The table shows both release candidates and experimental variants; not every configuration is distributed as an array. The 200-dimensional entropy model has the highest dev sentence-relatedness score among the tested embedding variants, but its improvement over lexical overlap is small and not tested for statistical significance. Entropy models have substantially lower synonym retrieval scores than PPMI and fastText. The evaluation does not establish a single best model for all tasks.

### Held-out SemRel2024 comparison

Five PPMI finalists were compared using the [SemRel2024](https://huggingface.co/datasets/SemRel/SemRel2024) Afrikaans development split (375 pairs). The recorded protocol locks the choice before loading the test split: highest dev Spearman, preferring a smaller dimension within 0.01 of the best score. Sentence scores use cosine similarity between mean unit word vectors over matched surface tokens, without lemmatizing benchmark sentences. Lexical overlap uses Jaccard similarity over matched token sets. The same matched vocabulary is used for the embedding comparison; fastText subword inference is not used.

| Model | Test Spearman | 95% cluster bootstrap CI | Sentence-disjoint subset (331 pairs) |
|---|---:|---:|---:|
| PPMI-SVD semantic 1000 | 0.65813 | [0.59478, 0.70872] | 0.64002 |
| fastText 300 | 0.54624 | [0.46778, 0.61662] | 0.53038 |
| Lexical overlap | 0.72423 | — | 0.71934 |

The paired SVD-minus-fastText difference is 0.11189, with 95% bootstrap CI [0.06335, 0.16254] (2,000 replicates, 359 sentence clusters). All 375 test pairs could be scored; matched token coverage was 77.76%. The sentence-disjoint subset excludes 44 pairs sharing a normalized sentence with dev. The overlap baseline is stronger on this test. Possible overlap of benchmark sentences with the unsupervised web training corpus has not been ruled out. Entropy-SVD variants were evaluated on dev only. No test scores are reported for these models. SemRel evaluates sentence relatedness, not direct word-level semantic accuracy.

### Numerical checks

The entropy word-document matrix contains 51,913,716 nonzero entries and no empty document columns or word rows. For the rank-50 decomposition, maximum orthogonality error is 1.61e-6 and maximum relative left residual is 0.01733; for the recovered rank-300 decomposition, these are 1.79e-6 and 0.05073 respectively. The maximum left relative residual over the first 15 components is below 0.000067 for both decompositions. The rank-300 decomposition was recomputed from the saved entropy matrix using the original settings after some arrays became unavailable. The recovered arrays are not bitwise identical to the original run. The maximum absolute difference in the retained 100-dimensional array was 6.94e-5, and the maximum singular-value difference was 8.94e-7. The largest change in development Spearman across the evaluated dimensions was about 0.000070. The table and figures use recovered high-rank results; the original and recovered metrics are compared in [recovery_comparison.csv](evaluation/recovery_comparison.csv). The original rank-50 geometry arrays remain unchanged. The exported arrays contain no zero vectors. These diagnostics assess numerical approximation, not linguistic quality.

## Visual summary

![PPMI development trade-off](figures/01_ppmi_pareto.png)

![Window and dimension](figures/02_ppmi_window_dimension.png)

![Entropy sentence relatedness, dev](figures/03_entropy_semrel_dev.png)

![Entropy synonym retrieval](figures/04_entropy_synonyms.png)

![Held-out SemRel test comparison](figures/05_semrel_test.png)

![Paired bootstrap difference](figures/06_semrel_paired_difference.png)

The export script generates these figures from saved aggregate results. See `evaluation/release_selection.csv` for the selection rationale.

## Usage

```python
import numpy as np
from huggingface_hub import hf_hub_download

repo = "YOUR_NAMESPACE/afrikaans-svd-embeddings"
folder = "models/ppmi_semantic_1000"
W = np.load(hf_hub_download(repo, f"{folder}/embeddings.npy"),
            allow_pickle=False)
with open(hf_hub_download(repo, f"{folder}/vocab.txt"), encoding="utf-8") as f:
    vocab = f.read().splitlines()
assert W.shape[0] == len(vocab)
idx = {w: i for i, w in enumerate(vocab)}
q = idx["wetenskap"]
scores = W @ W[q]  # PPMI vectors are already L2-normalized
scores[q] = -np.inf
ids = np.argsort(-scores)[:10]
print([(vocab[i], float(scores[i])) for i in ids])
```

For entropy vectors, use `models/document_entropy/embeddings_U_200d.npy` (or another dimension) and its matching vocabulary; normalize a temporary copy if computing cosine similarity. Replace `YOUR_NAMESPACE` with the actual repository owner. The example requires the export to be uploaded. For private repositories, authenticate with an authorized Hugging Face account. See `load_embeddings.py` for a general loader. No Transformers installation is needed.

## Limitations

The corpus is not genre-balanced or exhaustive. Automatic lemmatization can introduce errors, and residual markup, personal information, foreign-language strings and boilerplate may remain. The representations do not perform contextual word-sense disambiguation or infer vectors for out-of-vocabulary words. Native speaker validation has not been conducted. Nearest neighbor examples are diagnostic only. The primary PPMI model has a low mean random cosine similarity (0.00104), but higher hubness Gini than the matched fastText reference (0.86464 vs 0.85603). Lexical gold data are imperfect, analogy queries are correlated, and some relation subsets are small. Candidate spaces and dimensionalities must be taken into account when interpreting comparisons. The entropy weighting adapts the cited paper; exact equivalence to the laboratory's implementation is not claimed (vocabulary, length definition and SVD solver differ). The raw U representations have not yet been validated in a downstream topological study.

## Reproduction and access

`METHODS.md`, model metadata, aggregate evaluation tables and the export/loader code describe the saved models. The original training notebooks and corpus processing scripts are retained separately and require review before distribution; the export code is not a substitute for the original collection and training pipeline. The raw and lemmatized text corpora, source URL manifest, external benchmark records, reference fastText vectors and intermediate count matrices are not part of this release. Their transfer requires a separate provenance, rights and privacy review.

## Attribution

This work contains information from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). See [DATA_SOURCES.md](DATA_SOURCES.md) for all sources, scientific references and applicable third party terms. No project wide reuse license is assigned pending authorship and distribution approval.
