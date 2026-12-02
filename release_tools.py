"""Package the saved Afrikaans research models; never retrain or publish source texts.
Run prepare() first. Review the external audit and confirm rights before upload().
"""
from pathlib import Path
import hashlib
import json
import shutil
import re
import csv
import unicodedata
import numpy as np

KIT = Path(__file__).resolve().parent
BASE = Path('/content/gdrive/MyDrive/afrikaans_embeddings')
VOCAB_HASH = '6584c730d251fba56a165d23ca85ad66c0c9e469b23096cc84e5874345ea32d4'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def vocab_digest(words):
    return hashlib.sha256('\n'.join(words).encode('utf-8')).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_vocab(path):
    words = path.read_text(encoding='utf-8').splitlines()
    if len(set(words)) != len(words) or any(not w for w in words):
        raise ValueError(f'Empty or duplicate vocabulary entries: {path}')
    return words


def save_array(path, arr):
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, np.asarray(arr, dtype=np.float32), allow_pickle=False)
    tmp.replace(path)


def validate_array(path, words, dim, normalized):
    W = np.load(path, mmap_mode='r', allow_pickle=False)
    assert W.shape == (len(words), dim), (path, W.shape)
    assert W.dtype == np.float32, (path, W.dtype)
    max_norm_error = 0.0
    for start in range(0, len(words), 4096):
        chunk = W[start:start+4096]
        assert np.isfinite(chunk).all(), path
        norms = np.linalg.norm(chunk, axis=1)
        assert np.all(norms > 0), (path, 'zero vectors')
        if normalized:
            max_norm_error = max(max_norm_error, float(np.max(np.abs(norms-1))))
    if normalized:
        assert max_norm_error < 2e-5, (path, max_norm_error)
    return {'file': path.name, 'dimensions': dim, 'vocabulary': len(words),
            'dtype': 'float32', 'l2_normalized': normalized,
            'sha256': digest(path), 'bytes': path.stat().st_size}


def write_vocab(folder, words):
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'vocab.txt').write_text('\n'.join(words)+'\n', encoding='utf-8')


def ppmi_export(source, folder, words, window, rank, dim):
    meta = read_json(source/'decomposition_metadata.json')
    settings = meta['settings']
    assert settings['window'] == window
    assert settings.get('rank', settings.get('dimensions')) == rank
    assert settings['vocab_sha256'] == vocab_digest(words)
    assert settings['context_smoothing'] == .75
    Z = np.load(source/'word_projection.npy', mmap_mode='r', allow_pickle=False)
    s = np.load(source/'singular_values.npy', allow_pickle=False)
    assert Z.shape == (len(words), rank) and s.shape == (rank,)
    assert np.isfinite(s).all() and (s > 0).all()
    write_vocab(folder, words)
    # Alpha=0: reproduce the evaluated projection, not a fresh decomposition.
    path = folder/'embeddings.npy'
    tmp = folder/'embeddings.tmp.npy'
    W = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32,
                                  shape=(len(words), dim))
    sigma = s.astype(np.float64)
    scale = ((sigma[:dim] / sigma[0]) ** -1.0).astype(np.float32)
    for start in range(0, len(words), 4096):
        X = np.array(Z[start:start+4096, :dim], dtype=np.float32, copy=True)
        X *= scale[None, :]
        n = np.sqrt(np.einsum("ij,ij->i", X, X))
        assert np.isfinite(n).all() and (n > 0).all()
        W[start:start+len(X)] = X / n[:, None]
    W.flush()
    del W
    tmp.replace(path)
    write_json(folder/'metadata.json', {
        'method': 'PPMI-SVD', 'window': window, 'decomposition_rank': rank,
        'context_smoothing': .75, 'alpha': 0.0, 'centering': False,
        'postprocessing': 'none except row L2 normalization',
        'representation': 'row-normalized approximate U from X @ V',
        'training_vocabulary_sha256': vocab_digest(words),
        'source_decomposition_metadata_sha256': digest(source/'decomposition_metadata.json'),
        'settings': settings,
        'arrays': [validate_array(path, words, dim, True)]})


def entropy_export(low, high, folder, words):
    write_vocab(folder, words)
    records = []
    for src, dims, rank in [(low, [5,10,15,50],50),(high,[200],300)]:
        assert read_vocab(src/'vocab.txt') == words
        meta = read_json(src/'decomposition_metadata.json')
        config = meta['config']
        assert config['vocab_sha256'] == vocab_digest(words)
        assert config['rank'] == rank and config['representation'] == 'U'
        assert config['l2_normalization'] is False
        full = np.load(src/'word_embeddings_U.npy', mmap_mode='r', allow_pickle=False)
        assert full.shape == (len(words),rank)
        for dim in dims:
            name = f'embeddings_U_{dim}d.npy'
            arr = np.load(src/name, mmap_mode='r', allow_pickle=False)
            assert arr.shape == (len(words),dim)
            assert arr.dtype == np.float32
            assert np.array_equal(arr, full[:, :dim]), name
            shutil.copyfile(src/name, folder/name)
            record = validate_array(folder/name, words, dim, False)
            record['decomposition_rank'] = rank
            records.append(record)
        # Copy numerical metadata only; no source text or matrices.
        write_json(folder/f'decomposition_rank{rank}.json', meta)
    write_json(folder/'metadata.json', {'method':'relative_tf_normalized_entropy_svd',
        'representation':'raw U', 'l2_normalization':False,
        'document_length':'retained vocabulary tokens after masking',
        'vocabulary_sha256':vocab_digest(words), 'arrays':records})


def tfidf_export(src, folder):
    # Original saved scikit-learn artifacts are trusted local research files.
    # Use the fitted vectorizer for the canonical order; never refit.
    import joblib
    vec = joblib.load(src/'af_tfidf_vectorizer.joblib')
    svd = joblib.load(src/'af_svd_model.joblib')
    words = [str(x) for x in vec.get_feature_names_out()]
    assert len(words) == len(set(words)) == 150000
    assert svd.components_.shape == (200,len(words))
    assert svd.singular_values_.shape == (200,)
    write_vocab(folder, words)
    for name in ['af_svd_vocab.txt','vocab.txt']:
        if (src/name).is_file():
            assert read_vocab(src/name) == words, name
    saved = src/'af_svd_word_vectors.npy'
    if saved.is_file():
        W = np.load(saved,mmap_mode='r',allow_pickle=False)
    else:
        W = (svd.components_.T * svd.singular_values_[None,:]).astype(np.float32)
        norms = np.linalg.norm(W,axis=1)
        assert (norms>0).all()
        W /= norms[:,None]
    path = folder/'embeddings.npy'
    save_array(path,W)
    record = validate_array(path,words,200,True)
    write_json(folder/'metadata.json',{
        'method':'document TF-IDF-SVD', 'representation':'row-normalized V Sigma',
        'vocabulary_sha256':vocab_digest(words), 'dimensions':200,
        'training_stage':'initial-cleaned corpus (different vocabulary)',
        'vectorizer_settings':{k:vec.get_params()[k] for k in ['min_df','max_df','max_features','sublinear_tf','norm','use_idf']},
        'svd_settings':{'n_iter':int(svd.n_iter),'random_state':int(svd.random_state),'algorithm':svd.algorithm},
        'explained_variance_ratio_sum':float(svd.explained_variance_ratio_.sum()),
        'source_model_sha256':digest(src/'af_svd_model.joblib'),
        'source_vectorizer_sha256':digest(src/'af_tfidf_vectorizer.joblib'),
        'used_saved_array':saved.is_file(), 'arrays':[record]})


# Heuristic audit only; results remain local. Legitimate tokens may be flagged.
def audit_flags(w):
    flags = []
    if '@' in w: flags.append('at_sign_email_candidate')
    if re.search(r'(?i)https?[:/]|www\.|(?:\b|\.)[\w-]+\.(?:com|org|net|co\.za|za|info|biz|io|ru|af)(?:$|[/?:#])',w):
        flags.append('url_domain_candidate')
    if re.search(r'\d{7,}',w): flags.append('long_numeric_identifier_candidate')
    if re.fullmatch(r'(?:\d{1,3}\.){3}\d{1,3}',w): flags.append('ipv4_candidate')
    if any(unicodedata.category(c) in {'Cc','Cf'} for c in w): flags.append('control_format_character')
    if re.search(r'(?i)(?:hf_[a-z0-9]{20,}|(?:api[_-]?key|password|token)[=:])',w): flags.append('credential_candidate')
    return flags


def package_manifest(package):
    return {p.relative_to(package).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size}
            for p in sorted(package.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'}


def prepare(base=BASE, *, entropy_high=None, output_root=None):
    base=Path(base)
    SVD=base/'04_svd'; EVAL=base/'05_evaluation'
    deep=SVD/'deep_clean_retrain_v1'; grid=SVD/'clean_grid_search_v1'
    high=SVD/'clean_highrank_v1'; validation=EVAL/'final_validation_v1'
    ent=SVD/'entropy_document_svd_v1'
    ent_high=Path(entropy_high) if entropy_high is not None else SVD/'entropy_document_svd_recovered_20261202_182619'
    assert (ent_high/'recovery_comparison.csv').is_file(), 'Use the verified recovered experiment folder'
    for name in ['word_embeddings_U.npy','embeddings_U_200d.npy','decomposition_metadata.json','vocab.txt']:
        assert (ent_high/name).is_file(), f'Missing recovered artifact: {ent_high/name}'
    tf=SVD/'experiments_v1'/'clean_200_v1'
    words=read_vocab(deep/'vocab.txt')
    assert len(words)==147971 and vocab_digest(words)==VOCAB_HASH
    assert read_json(deep/'config.json')['vocab_sha256']==VOCAB_HASH
    # Confirm the recorded selection and main held-out metrics from aggregate CSV.
    with (validation/'finalists_comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        finalists = {r['model']: r for r in csv.DictReader(f)}
    assert abs(float(finalists['semantic_1000']['spearman_test']) - .65813) < 1e-5
    assert abs(float(finalists['fasttext_300']['spearman_test']) - .54624) < 1e-5
    for p in [validation/'test_results.csv', validation/'test_bootstrap_ci.csv',
              ent_high/'entropy_comparison.csv', high/'combined_summary.csv']:
        assert p.is_file(), f'Missing required evaluation file: {p}'
    root=Path(output_root) if output_root is not None else Path('/content/afrikaans_release_final')
    package=root/'package'; review=root/'local_review'
    package.mkdir(parents=True,exist_ok=True); review.mkdir(parents=True,exist_ok=True)
    models=package/'models'
    for f in ['README.md','DATA_SOURCES.md','METHODS.md','load_embeddings.py','requirements.txt','release_tools.py','selection_figures.py']:
        shutil.copyfile(KIT/('MODEL_CARD.md' if f == 'README.md' and (KIT/'MODEL_CARD.md').is_file() else f),package/f)
    print('Exporting PPMI semantic 1000...',flush=True)
    ppmi_export(high/'window_10',models/'ppmi_semantic_1000',words,10,1000,1000)
    print('Exporting PPMI compact 400...',flush=True)
    ppmi_export(grid/'window_15',models/'ppmi_compact_400',words,15,600,400)
    print('Exporting raw entropy U...',flush=True)
    entropy_export(ent,ent_high,models/'document_entropy',words)
    print('Exporting document TF-IDF...',flush=True)
    tfidf_export(tf,models/'document_tfidf_200')
    print('Copying aggregate evaluation tables...',flush=True)
    evaluation=package/'evaluation'; evaluation.mkdir(exist_ok=True)
    # Deliberately allowlist aggregate tables, never example text/benchmark records.
    files=[(high,'combined_summary.csv'),(high,'pareto_frontier.csv'),
           (high,'highrank_tradeoff.png'),(validation,'finalists_comparison.csv'),
           (validation,'dev_results.csv'),(validation,'test_results.csv'),
           (validation,'test_bootstrap_ci.csv'),(validation,'test_sentence_disjoint.csv'),
           (validation,'locked_selection.json'),(validation,'validation_protocol.json'),
           (validation,'geometry_and_hubness.csv'),
           (ent_high,'entropy_comparison.csv'),(ent_high,'comparison_with_previous_models.csv'),
           (ent_high,'recovery_comparison.csv')]
    missing=[]
    for source,name in files:
        if (source/name).is_file(): shutil.copyfile(source/name,evaluation/name)
        else: missing.append(name)
    # Recheck selection and create aggregate-only release figures.
    from selection_figures import make_figures
    make_figures(base, package)
    # Recreate audit only when preparing (never send the audit to HF).
    records=[]
    for folder in sorted(models.iterdir()):
        for i,w in enumerate(read_vocab(folder/'vocab.txt')):
            flags=audit_flags(w)
            if flags: records.append((folder.name,i,w,';'.join(flags)))
    with (review/'vocabulary_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['model','row_zero_based','word','reason'])
        for model,i,w,reason in records:
            safe_word = ("'"+w) if w.startswith(('=','+','-','@','\t','\r','\n')) else w
            writer.writerow([model,i,safe_word,reason])
    # Only expected package paths can pass upload validation.
    expected={'README.md','DATA_SOURCES.md','METHODS.md','load_embeddings.py','requirements.txt','release_tools.py','selection_figures.py'}
    for name in ['ppmi_semantic_1000','ppmi_compact_400','document_tfidf_200']:
        expected.update(f'models/{name}/{f}' for f in ['vocab.txt','metadata.json','embeddings.npy'])
    expected.update('models/document_entropy/'+f for f in ['vocab.txt','metadata.json','decomposition_rank50.json','decomposition_rank300.json']+[f'embeddings_U_{d}d.npy' for d in [5,10,15,50,200]])
    expected.update('evaluation/'+name for source,name in files if (source/name).is_file())
    expected.add('evaluation/release_selection.csv')
    expected.update('figures/'+f for f in ['01_ppmi_pareto.png','02_ppmi_window_dimension.png','03_entropy_semrel_dev.png','04_entropy_synonyms.png','05_semrel_test.png','06_semrel_paired_difference.png'])
    manifest=package_manifest(package)
    assert set(manifest)==expected, f'Unexpected/missing package files: {set(manifest)^expected}'
    write_json(package/'MANIFEST.json',manifest)
    summary={'package':str(package),'files':len(manifest)+1,'megabytes':round(sum(v['bytes'] for v in manifest.values())/1e6,2),'flagged_vocabulary_rows':len(records),'unique_flagged_tokens':len({w for _,_,w,_ in records}),'audit_file':str(review/'vocabulary_review.csv'),'missing_evaluation_tables':missing,'upload_performed':False}
    write_json(review/'prepare_summary.json',summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('PREPARED — NOT UPLOADED. Inspect local_review/vocabulary_review.csv before upload.')
    return package


def upload(repo_id, token, base=BASE, *, output_root=None, reviewed_and_authorized=False):
    from huggingface_hub import HfApi
    if not reviewed_and_authorized:
        raise ValueError('Review vocabulary, package and distribution rights first.')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/afrikaans-svd-embeddings',repo_id):
        raise ValueError('Enter your exact namespace/afrikaans-svd-embeddings repository ID.')
    package=(Path(output_root) if output_root is not None else Path('/content/afrikaans_release_final'))/'package'
    manifest=read_json(package/'MANIFEST.json')
    assert package_manifest(package)==manifest, 'Local package changed; review and prepare again.'
    api=HfApi(token=token)
    info=api.model_info(repo_id=repo_id)
    if info.private is not True:
        raise ValueError('Stop: target repository must be private.')
    # Do not silently overwrite an unrelated repository or upload extra files.
    remote=set(api.list_repo_files(repo_id=repo_id,repo_type='model'))
    unexpected=remote-(set(manifest)|{'MANIFEST.json','.gitattributes'})
    if unexpected:
        raise ValueError(f'Repository already contains unreviewed files: {sorted(unexpected)}')
    api.upload_folder(repo_id=repo_id,repo_type='model',folder_path=package,
                      allow_patterns=sorted(set(manifest)|{'MANIFEST.json'}),
                      commit_message='Add reviewed Afrikaans SVD research release')
    info=api.model_info(repo_id=repo_id)
    assert info.private is True
    remote=set(api.list_repo_files(repo_id=repo_id,repo_type='model'))
    assert (set(manifest)|{'MANIFEST.json'}).issubset(remote)
    print('UPLOAD COMPLETE — private repository:',f'https://huggingface.co/{repo_id}')
    print('Files verified by name:',len(manifest)+1)
