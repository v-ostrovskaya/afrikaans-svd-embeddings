"""Read saved aggregate development/test metrics; no model fitting or new test access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_figures(base, package):
    base, package = Path(base), Path(package)
    ev = package/'evaluation'
    figures = package/'figures'
    figures.mkdir(exist_ok=True)
    grid = pd.read_csv(ev/'combined_summary.csv')
    if 'model' not in grid.columns and str(grid.columns[0]).startswith('Unnamed:'):
        grid = grid.rename(columns={grid.columns[0]:'model'})
    assert {'model','synonyms','country_capital'} <= set(grid.columns), grid.columns.tolist()
    assert len(grid) == 81 and grid.model.is_unique, 'Expected 80 PPMI configurations and one fastText reference'
    grid[['synonyms','country_capital']] = grid[['synonyms','country_capital']].apply(pd.to_numeric,errors='raise')
    assert np.isfinite(grid[['synonyms','country_capital']]).all().all()
    ft = grid.loc[grid.model.str.startswith('fasttext')]
    ppmi = grid.loc[grid.model.str.startswith('clean_')].copy()
    assert len(ft)==1 and len(ppmi)==80
    assert int(((ppmi.synonyms > ft.iloc[0].synonyms) & (ppmi.country_capital > ft.iloc[0].country_capital)).sum()) == 16
    best = ppmi.loc[ppmi.synonyms.idxmax()]
    assert best.model == 'clean_w10_k1000_a0_rank1000', best.model
    assert abs(best.synonyms - .13470)<1e-5
    assert abs(ft.iloc[0].synonyms - .09685)<1e-5
    finalists = pd.read_csv(ev/'finalists_comparison.csv')
    assert {'model','dimensions','synonyms','country_capital','spearman_dev','spearman_test'} <= set(finalists.columns), finalists.columns.tolist()
    assert finalists.model.is_unique
    ppmi_final = finalists.loc[finalists.model!='fasttext_300']
    assert len(ppmi_final)==5
    assert ppmi_final.loc[ppmi_final.spearman_dev.idxmax(),'model']=='semantic_1000'
    entropy = pd.read_csv(ev/'entropy_comparison.csv').sort_values('dimension')
    assert entropy.dimension.tolist()==[50,100,200,300]
    assert int(entropy.loc[entropy.spearman_dev.idxmax(),'dimension'])==200
    assert abs(float(entropy.loc[entropy.dimension==200,'spearman_dev'].iloc[0])-.71451)<1e-5
    dev = pd.read_csv(ev/'dev_results.csv').set_index('model')
    test = pd.read_csv(ev/'test_results.csv').set_index('model')
    ci = pd.read_csv(ev/'test_bootstrap_ci.csv').set_index('metric')
    assert {'semantic_1000','fasttext_300','lexical_overlap'} <= set(test.index)
    assert abs(test.loc['semantic_1000','spearman_test']-.65813)<1e-5
    assert abs(test.loc['fasttext_300','spearman_test']-.54624)<1e-5
    assert abs(test.loc['lexical_overlap','spearman_test']-.72423)<1e-5
    assert ci.loc['difference_svd_minus_fasttext','ci95_lower']>0
    # A compact candidate is a deliberate size/quality tradeoff, not a global winner.
    choices = pd.DataFrame([
        ['ppmi_semantic_1000',1000,'Highest synonym MRR across cleaned PPMI grid; best SemRel dev among locked PPMI finalists'],
        ['ppmi_compact_400',400,'Smaller representation; synonym and country-capital MRR exceed matched fastText on development tasks'],
        ['document_entropy',5,'Raw U for geometry; rank-50 prefix'],
        ['document_entropy',10,'Raw U for geometry; rank-50 prefix'],
        ['document_entropy',15,'Raw U for geometry; rank-50 prefix'],
        ['document_entropy',50,'Raw U for geometry; rank-50 decomposition'],
        ['document_entropy',200,'Highest SemRel dev among tested entropy dimensions; rank-300 prefix'],
        ['document_tfidf_200',200,'Classical document baseline; earlier vocabulary'],
    ],columns=['directory','dimension','selection_reason'])
    compact = finalists.set_index('model').loc['compact_400']
    assert compact.synonyms>ft.iloc[0].synonyms and compact.country_capital>ft.iloc[0].country_capital
    choices.to_csv(ev/'release_selection.csv',index=False)
    # Pareto front: maximize both development metrics.
    xy=ppmi[['country_capital','synonyms']].to_numpy()
    keep=np.array([not np.any(np.all(xy>=p,axis=1)&np.any(xy>p,axis=1)) for p in xy])
    pareto=ppmi.loc[keep].sort_values('country_capital')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(figures/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.scatter(ppmi.country_capital,ppmi.synonyms,alpha=.55,s=22,label='PPMI configurations (80)')
    ax.plot(pareto.country_capital,pareto.synonyms,'o--',ms=4,label='PPMI Pareto frontier')
    ax.scatter(ft.country_capital,ft.synonyms,marker='D',s=75,label='Official fastText 300')
    ax.scatter([best.country_capital,compact.country_capital],[best.synonyms,compact.synonyms],marker='*',s=140,label='Release PPMI candidates')
    ax.set(xlabel='Country–capital analogy MRR (development)',ylabel='Synonym MRR (development)',title='Lexical quality trade-off on shared vocabulary')
    ax.legend(fontsize=8);ax.grid(alpha=.2);finish(fig,'01_ppmi_pareto.png')
    # Compare windows on matched rank-600 grid only, alpha=0, no postprocessing.
    matched=ppmi.model.str.extract(r'^clean_w(5|10|15)_k(200|300|400|600)_a0$')
    subset=ppmi.loc[matched[0].notna()].copy()
    subset['window']=matched.loc[subset.index,0].astype(int)
    subset['dimension']=matched.loc[subset.index,1].astype(int)
    assert len(subset)==12, 'Expected 12 unprocessed alpha=0 grid rows'
    fig,ax=plt.subplots(figsize=(8,4.6))
    for w,g in subset.groupby('window'):
        g=g.sort_values('dimension');ax.plot(g.dimension,g.synonyms,'o-',label=f'Window {w}')
    ax.axhline(ft.iloc[0].synonyms,ls='--',color='gray',label='fastText 300')
    ax.set(xlabel='Embedding dimension (rank-600 decomposition)',ylabel='Synonym MRR (development)',title='Context window and dimension at alpha=0')
    ax.legend();ax.grid(alpha=.2);finish(fig,'02_ppmi_window_dimension.png')
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(entropy.dimension,entropy.spearman_dev,'o-',label='Entropy-SVD')
    for key,label in [('lexical_overlap','Lexical overlap'),('semantic_1000','PPMI semantic 1000'),('fasttext_300','fastText 300')]:
        ax.axhline(dev.loc[key,'spearman_dev'],ls='--',label=label)
    ax.set(xlabel='Dimension',ylabel='Spearman correlation (dev)',title='Sentence relatedness: entropy model dimension')
    ax.set_xticks(entropy.dimension);ax.legend(fontsize=8);ax.grid(alpha=.2);finish(fig,'03_entropy_semrel_dev.png')
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(entropy.dimension,entropy.synonyms_mrr,'o-',label='Entropy-SVD')
    ax.axhline(best.synonyms,ls='--',label='PPMI semantic 1000')
    ax.axhline(ft.iloc[0].synonyms,ls='--',label='fastText 300')
    ax.set(xlabel='Dimension',ylabel='Synonym MRR (development)',title='Lexical retrieval: entropy model dimension')
    ax.set_xticks(entropy.dimension);ax.legend(fontsize=8);ax.grid(alpha=.2);finish(fig,'04_entropy_synonyms.png')
    fig,ax=plt.subplots(figsize=(8,4.3))
    names=['semantic_1000','fasttext_300','lexical_overlap'];labels=['PPMI semantic 1000','Official fastText 300','Lexical overlap']
    vals=[float(test.loc[n,'spearman_test']) for n in names]
    ax.barh(labels,vals,alpha=.75)
    for i,(name,v) in enumerate(zip(names,vals)):
        if name in ci.index:
            lo,hi=ci.loc[name,['ci95_lower','ci95_upper']].astype(float)
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='none',color='black',capsize=4)
        ax.text(v+.012,i+.21,f'{v:.3f}',fontsize=9)
    ax.invert_yaxis();ax.set_xlim(0,1);ax.set(xlabel='Spearman correlation (test, 375 pairs)',title='Held-out comparison of locked PPMI model')
    ax.text(.01,-.23,'95% cluster bootstrap intervals shown where available. Entropy not tested.',transform=ax.transAxes,fontsize=8)
    finish(fig,'05_semrel_test.png')
    fig,ax=plt.subplots(figsize=(7,2.1)); diff=vals[0]-vals[1]
    lo,hi=ci.loc['difference_svd_minus_fasttext',['ci95_lower','ci95_upper']].astype(float)
    ax.errorbar(diff,0,xerr=[[diff-lo],[hi-diff]],fmt='o',capsize=5)
    ax.axvline(0,color='gray',ls='--');ax.set_yticks([]);ax.set(xlim=(-.035,.2),xlabel='Spearman difference: PPMI minus fastText',title='Paired cluster bootstrap, 95% CI')
    finish(fig,'06_semrel_paired_difference.png')
    print('\nFINAL SELECTION (no new training or test evaluation):')
    print(choices.to_string(index=False))
    print('Best synonym model:',best.model, float(best.synonyms))
    print('Best entropy dev:',200,.71451)
    print('Figures saved:',len(list(figures.glob('*.png'))))
    return choices
