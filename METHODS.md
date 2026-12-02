# Methodology and reproducibility notes

## Corpus preparation

1. Select the Afrikaans `afr_Latn` records, including records identified as Afrikaans Wikipedia articles. The retained raw data are stored as JSONL gzip, preserving record boundaries, IDs and URLs where available.
2. Deduplicate using NFC and normalized whitespace, preserving case, and repeated decoded Wikipedia article titles from desktop/mobile article URLs. Keep the first occurrence. Of 227,426 records, 222 repeated Wikipedia titles and 2 exact normalized-text duplicates were removed. This is not near-duplicate detection.
3. Run Stanza 1.15.0 (`af`, `tokenize,pos,lemma`) with the Afrikaans models used in the original run. Normalize apostrophes, preserve `'n`, remove punctuation tokens, map numeric POS tokens to `[NUM]`, use lowercase lemmas (falling back to surface text) and join internal whitespace with underscores. Write one document per line; a manifest connects corpus row to original record.
4. Initial cleaning normalizes numeric markers and selected edge punctuation and removes selected invalid tokens, while retaining legitimate hyphenated and alphanumeric forms. The initial-cleaned file contains 148,536,422 tokens in 227,202 documents.
5. For final PPMI and entropy counts, use the saved final 147,971-word vocabulary; apply ten targeted lemma/encoding mappings (57,208 occurrences in the recorded run) and mask repeated boilerplate templates. OOV/masked positions are retained for context distances rather than compressing the sequence. No contexts cross document boundaries. These rules were applied during matrix construction, not saved as a new fully materialized final text corpus. The exact original cleaning configuration and exclusion lists are retained in the working archive and need review before distribution.

## Document TF-IDF baseline

Document-by-term TF-IDF, `min_df=5`, `max_df=0.95`, at most 150,000 features, sublinear term frequency, document L2 normalization, randomized TruncatedSVD at 200 components, 7 iterations and seed 42. Word vectors are row-normalized right singular vectors scaled by singular values (V Sigma). This model uses the earlier initial-cleaned corpus vocabulary; it is not the final context vocabulary.

## Context PPMI-SVD

Let C be the symmetric word-context count matrix, r_i its row totals and c_j its column totals. Count all positions at distance 1 through w on either side, with uniform distance weights within documents. Exclude masked/OOV tokens as events while preserving their positions. The PPMI matrix has entries on observed co-occurrences:

X_ij = max(0, log(C_ij * sum_j(c_j^beta) / (r_i * c_j^beta))), beta = 0.75.

Randomized truncated SVD with 15 iterations, 30 oversamples and seed 42 gives X approximately U Sigma V^T. The saved projection Z = X V approximates U Sigma. The first k columns of Z are scaled by (sigma / sigma_1)^(alpha - 1), then row-normalized. Both PPMI release candidates use alpha = 0 and no centering or All-but-the-Top postprocessing. Thus they approximate row-normalized U, not raw orthonormal columns.

- Semantic 1000: window 10, decomposition rank 1000, dimensions 1000.
- Compact 400: window 15, decomposition rank 600, dimensions 400.

Development experiments also tested windows 5, 10, 15, dimensions 200 through 1000, spectral scaling and postprocessing. The cleaned experiment set contains 80 configurations, including higher-rank variants. It is not a set of 80 independent model-training runs: several representations share a decomposition.

## Entropy document SVD

Adapted from [Gromov et al. (2024)](https://doi.org/10.1155/2024/8863360). For word i and document j, k_ij is the retained count, p_ij = k_ij / sum_l(k_il). Let N be the number of documents. The normalized entropy is epsilon_i = -sum_j(p_ij log(p_ij)) / log(N), with zero-probability terms omitted. The matrix is

S_ij = (1 - epsilon_i) * k_ij / sum_r(k_rj).

The denominator counts only tokens retained in the final training vocabulary after cleaning and masking. S is a sparse word-by-document matrix of shape (147971, 227202), with 51,913,716 nonzero entries. The original paper's mathematical weighting and left-vector representation are adapted; this implementation uses a restricted vocabulary and randomized SVD instead of the solver reported in the paper. We do not claim exact reproduction of the authors' pipeline.

Fit randomized SVD (10 iterations, 20 oversamples, seed 42) and retain raw U, without multiplying by Sigma or normalizing rows. The low-dimensional 5, 10, 15 and 50 vectors come from the rank-50 run; 100, 200 and 300 are prefixes of the separate rank-300 run. Release the 200-dimensional prefix for sentence-relatedness experiments and the rank-50 prefixes for geometric research. The rank-300 experiment was repeated from the existing weighted matrix with identical recorded parameters. The recovered high-rank arrays were evaluated again and are not bitwise identical to the original arrays. The original and recovered aggregate metrics are preserved in `evaluation/recovery_comparison.csv`. The rank-50 geometry representations were not recomputed. No downstream geometry/topology validation has been completed.

## Evaluation

Lexical cosine ranking excludes the source word; country-capital 3CosAdd excludes all three query words. Strict-greater rank is 1 + the count of candidate scores strictly greater than the target. MRR averages reciprocal ranks; Hit@10 measures the fraction ranked at most 10. The common vocabulary and matched external vectors exclude OOV entries (including fastText subword inference); casefold matching is used for external vectors where exact matches are unavailable. Development data are reused across configurations.

SemRel2024 Afrikaans: NFC, casefold, apostrophe normalization, simple surface-token regex, numeric marker mapping, discard OOV in the common vocabulary. Average unit word vectors and cosine-score the sentence pair. Spearman correlation with human ratings. Compare a Jaccard baseline on matched token sets. Five PPMI finalists were selected by development results, with the recorded rule selecting the highest dev Spearman and preferring smaller dimension within 0.01 of the best, before loading the test split; paired cluster bootstrap resamples connected components of shared normalized test sentences. Entropy variants are compared on dev only. All claims must distinguish dev scores and held-out test scores. See [MODEL_CARD.md](MODEL_CARD.md) for detailed metrics and limitations.

## Reproduction status

This kit exports and verifies already trained saved arrays. It does not rerun or replace the historical corpus builder, Stanza jobs, training or evaluation notebooks. The complete original collection and training code, source revisions, configurations and environment details are required for an end to end reproducibility claim. The raw data and processed documents are retained separately in the research archive.
