# Data sources, references and licensing

## Training data

This work contains information from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The language and script selection is `afr_Latn`. FineWeb-2 is derived from Common Crawl. See the [Common Crawl terms of use](https://commoncrawl.org/terms-of-use). ODC-By governs database rights and requires attribution; it is not a blanket license for individual web texts. The original source notices must be retained where applicable. The precise upstream revision, collection date and source manifest have not been independently verified in this review.

The retained collection includes 7,803 documents identified by Afrikaans Wikipedia article URLs. This count refers to retained documents, not the percentage of tokens or an independently verified complete Wikipedia dump. Wikimedia text is generally available under CC BY-SA 4.0, with possible additional or alternative terms. See the [Wikimedia reuse guidance](https://foundation.wikimedia.org/wiki/Legal:Wikimedia_Developer_App_Guidelines/Frequently_asked_questions). Any redistribution of article text or adapted text requires verification of article provenance, applicable license, attribution and notices, and indication of changes where required.

## Tools and evaluation resources

| Resource | Role | Terms and distribution boundary |
|---|---|---|
| [Stanza](https://stanfordnlp.github.io/stanza/) | Afrikaans tokenization, POS tagging and lemmatization | [Apache 2.0 for the software](https://github.com/stanfordnlp/stanza/blob/main/LICENSE). Model and training data terms may differ. No Stanza weights bundled. |
| [Wikidata](https://www.wikidata.org/) | Country and capital analogies | [CC0 for structured data](https://www.wikidata.org/wiki/Wikidata:Licensing). Only aggregate results are included. |
| [Kaikki Afrikaans](https://kaikki.org/dictionary/Afrikaans/index.html) | Lexical relations extracted from English Wiktionary | Original Wiktionary content terms apply; see Wikimedia reuse guidance. The exact extract date and file hash must be recovered from the research archive if available. No dictionary or lexical gold records bundled. |
| [SemRel2024](https://huggingface.co/datasets/SemRel/SemRel2024) | Afrikaans dev and test sentence relatedness | No explicit reuse license was located in the checked dataset card or [source repository](https://github.com/semantic-textual-relatedness/Semantic_Relatedness_SemEval2024). Cite both papers below. No sentence texts, labels or example level predictions bundled. |
| [fastText crawl vectors](https://fasttext.cc/docs/en/crawl-vectors.html) | Matched Afrikaans reference, 300 dimensions | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) for the vectors. The exact reference is `cc.af.300.vec.gz`, not a locally trained fastText model. No fastText weights or matched reference arrays bundled. |

## Scientific references

* Penedo, G., et al. (2025). [FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language](https://arxiv.org/abs/2506.20920). COLM 2025.
* Qi, P., Zhang, Y., Zhang, Y., Bolton, J., & Manning, C. D. (2020). [Stanza: A Python Natural Language Processing Toolkit for Many Human Languages](https://aclanthology.org/2020.acl-demos.14/). ACL System Demonstrations.
* Levy, O., & Goldberg, Y. (2014). [Neural Word Embedding as Implicit Matrix Factorization](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html). NeurIPS 27.
* Levy, O., Goldberg, Y., & Dagan, I. (2015). [Improving Distributional Similarity with Lessons Learned from Word Embeddings](https://aclanthology.org/Q15-1016/). Transactions of the Association for Computational Linguistics, 3.
* Mu, J., & Viswanath, P. (2018). [All-but-the-Top: Simple and Effective Postprocessing for Word Representations](https://openreview.net/pdf?id=HkuGJ3kCb). ICLR.
* Gromov, V. A., Borodin, N. S., & Yerbolova, A. S. (2024). [A Language and Its Dimensions: Intrinsic Dimensions of Language Fractal Structures](https://doi.org/10.1155/2024/8863360). Complexity, Article 8863360. The entropy weighting and use of left singular vectors are adapted, not claimed as original contributions of this project.
* Ylonen, T. (2022). [Wiktextract: Wiktionary as Machine-Readable Structured Data](https://aclanthology.org/2022.lrec-1.140/). LREC.
* Grave, E., Bojanowski, P., Gupta, P., Joulin, A., & Mikolov, T. (2018). [Learning Word Vectors for 157 Languages](https://aclanthology.org/L18-1550/). LREC.
* Ousidhoum, N., et al. (2024). [SemRel2024: A Collection of Semantic Textual Relatedness Datasets for 13 Languages](https://aclanthology.org/2024.findings-acl.147/). Findings of ACL.
* Ousidhoum, N., et al. (2024). [SemEval Task 1: Semantic Textual Relatedness for African and Asian Languages](https://aclanthology.org/2024.semeval-1.272/). SemEval.

## Project release rights

This package is prepared for authorized academic review. Authorship, institutional or project agreements, and the rights to distribute the original code and vectors must be confirmed before public release. No general reuse license is granted by this draft. A future license for original contributions cannot override rights in third party materials. Using a reference model for evaluation does not by itself establish that its license applies to independently trained vectors.

The separate model release contains numerical model arrays, vocabularies, metadata, aggregate evaluation results, figures and export utilities. This code repository includes historical research notebooks with outputs removed, not the corpus, vocabulary files, full benchmark records, reference weights or intermediate matrices. Notebook code includes limited diagnostic examples and resource links. Vocabularies and vectors may still contain or encode source information; review privacy risks and flagged tokens before authorized transfer. Private repository visibility does not itself establish permission to distribute.
