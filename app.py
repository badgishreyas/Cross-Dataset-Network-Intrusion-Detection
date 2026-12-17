"""Research dashboard for the executed IDS notebook; no model training or live inference."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='IDS | Research Observatory', page_icon='🛡️', layout='wide')
ROOT = Path(__file__).resolve().parent / 'advanced_ids_results'
NAMES = {'RF':'Random Forest','ExtraTrees':'Extra Trees','HistGB':'Histogram Gradient Boosting','LR':'Logistic Regression','IF':'Isolation Forest','OCSVM':'One-Class SVM','MLP':'MLP Reconstruction','SoftVote':'Soft Voting','FewShotStack':'Few-Shot Stacking'}
GROUPS = {k:'Supervised' for k in ['RF','ExtraTrees','HistGB','LR']} | {k:'Novelty detection' for k in ['IF','OCSVM','MLP']}
METRICS = {'f1':'F1-score','accuracy':'Accuracy','precision':'Precision','recall':'Recall','auc':'ROC-AUC','balanced_accuracy':'Balanced accuracy','ap':'Average precision','mcc':'MCC','fpr':'False-positive rate'}
COLORS = ['#167D9A','#E69F45','#7966B0','#429C83','#C45D75','#6685B5','#A68B56','#7D8794']
st.markdown('''<style>
.block-container {max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(120,140,160,.28); border-radius: 12px; padding: 16px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(120,140,160,.22);}
.hero {background: linear-gradient(120deg,#10283e,#174d63); color:white; padding: 28px; border-radius:16px; margin-bottom:22px;}
.hero h1 {color:white; font-size: 2rem; margin: 0 0 10px; padding:0;}
.hero p {color:#d6e8ef; margin:0; line-height:1.6;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path)

def load(name, required):
    path = ROOT / name
    if not path.exists():
        return pd.DataFrame(), f'Missing {name}'
    try:
        d = read_csv(str(path), path.stat().st_mtime_ns).copy()
        missing = set(required)-set(d.columns)
        if missing: return pd.DataFrame(), f'{name}: missing columns {sorted(missing)}'
        if {'tp','tn','fp','fn'} <= set(d.columns):
            total = d[['tp','tn','fp','fn']].sum(axis=1)
            d['accuracy'] = (d.tp+d.tn)/total.where(total>0)
        if 'model' in d: d['model_name'] = d.model.map(NAMES).fillna(d.model)
        if {'source','target'} <= set(d.columns): d['direction'] = d.source+' → '+d.target
        return d, None
    except (OSError, ValueError, pd.errors.ParserError) as e:
        return pd.DataFrame(), f'{name}: {e}'

r, er = load('results.csv',['source','target','seed','features','model','protocol','budget','f1','precision','recall','auc'])
a, ea = load('dataset_audit.csv',['dataset','rows','attacks'])
ad, ed = load('adaptation_results.csv',['source','target','seed','model','protocol','budget','label_count','f1'])
sh, es = load('shift.csv',['source','target','seed','feature','ks'])

def require(d, error=None):
    if d.empty:
        st.warning(error or 'No matching experimental records.'); st.stop()

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

def chart(fig, key=None):
    fig.update_layout(colorway=COLORS, margin=dict(l=12,r=12,t=55,b=12), legend_title_text='', font=dict(size=13))
    st.plotly_chart(fig, use_container_width=True, key=key)

def table(d, key):
    st.dataframe(d, use_container_width=True, hide_index=True)
    st.download_button('Download table (CSV)', d.to_csv(index=False), file_name=key+'.csv', mime='text/csv', key=key)

def metric_choice(d, key):
    return st.selectbox('Evaluation metric', [m for m in METRICS if m in d], format_func=METRICS.get,key=key)

def feature_choice(key):
    return st.radio('Feature representation',['invariant','directional'],horizontal=True,key=key)

def core(d):
    return d[(d.source=='CICIDS2017') & d.target.isin(['CICIDS2018','UNSW_NB15'])]

def zero(mode, primary=True):
    d=r[(r.protocol=='zero_shot') & (r.features==mode)]
    return core(d) if primary else d

def individual(d):
    d=d[d.model.isin(GROUPS)].copy(); d['paradigm']=d.model.map(GROUPS); return d

def grouped(d, keys, metric):
    return d.groupby(keys,as_index=False)[metric].agg(mean='mean',std='std',runs='count')

def model_plot(d, metric, key):
    require(d)
    g=grouped(d,['model_name','direction'],metric)
    chart(px.bar(g,x='model_name',y='mean',color='direction',barmode='group',error_y='std',labels={'mean':METRICS[metric],'model_name':'Model'},title='Mean performance ± standard deviation'),key)
    cols=[m for m in METRICS if m in d]
    table(d.groupby(['direction','model_name'],as_index=False)[cols].mean().round(4),key+'_table')

st.sidebar.title('IDS / Research')
st.sidebar.caption('MSc.Data Science, AI, and Digital Business • Shreyas Shrikant Badgi • GISMA University Of Applied Science')
section=st.sidebar.radio('Explore',['Core thesis','Extended experiments','Research findings'])
pages={'Core thesis':['Overview','Dataset analysis','Methodology','In-domain performance','CICIDS2017 zero-shot','Paradigm comparison','Generalisation gap'], 'Extended experiments':['All six directions','Few-shot stacking','CORAL & limited labels','Noise robustness','Distribution shift'], 'Research findings':['Research questions','Conclusion & recommendations']}
page=st.sidebar.radio('Navigation',pages[section])
st.sidebar.divider()
for name,d,e in [('Core results',r,er),('Dataset audit',a,ea),('Adaptation',ad,ed),('Shift analysis',sh,es)]:
    if e: st.sidebar.caption('⚠ '+e)
    else: st.sidebar.caption(f'✓ {name} · {len(d):,} rows')
st.sidebar.caption('Offline experimental evidence • Not a live IDS')

if page=='Overview':
    hero('Cross-Dataset Intrusion Detection','Supervised and unsupervised machine learning · MSc research dashboard')
    c=st.columns(4)
    c[0].metric('Valid records loaded',f'{int(a.rows.sum()):,}' if not a.empty else 'Unavailable')
    c[1].metric('Datasets',a.dataset.nunique() if not a.empty else '—')
    c[2].metric('Individual models',r[r.model.isin(GROUPS)].model.nunique() if not r.empty else '—')
    c[3].metric('Transfer directions',r[r.protocol=='zero_shot'].direction.nunique() if not r.empty else '—')
    st.subheader('Research focus')
    st.write('Train on CICIDS2017, evaluate on unseen CICIDS2018 and UNSW-NB15 without retraining, and compare learning paradigms under distribution shift.')
    st.info('The notebook performs training and evaluation. This dashboard reads the exported experimental results only.')
    if not r.empty:
        d=individual(zero('invariant'))
        if not d.empty: model_plot(d,'f1','overview')
    st.caption('Additional transfer directions and target-assisted experiments are supplementary to the original proposal.')
elif page=='Dataset analysis':
    hero('Dataset landscape','Valid network flows and class imbalance')
    require(a,ea); d=a.copy(); d['benign']=d.rows-d.attacks; d['attack_pct']=100*d.attacks/d.rows
    chart(px.bar(d,x='dataset',y=['benign','attacks'],barmode='stack',title='Valid records by traffic class'))
    chart(px.bar(d,x='dataset',y='attack_pct',text_auto='.2f',title='Attack prevalence (%)'))
    table(d,'dataset_audit')
elif page=='Methodology':
    hero('Experimental methodology','Source-only evaluation first; target-assisted experiments separately')
    st.markdown('''### Core pipeline
1. Load and clean three benchmark datasets; harmonise five common flow attributes and duration units.
2. Construct 10 invariant or 14 directional features using logarithmic transformations.
3. Fit source-only preprocessing and models using capped source training samples; calibrate thresholds on source validation data.
4. Evaluate on source holdout and unseen target test subsets. Repeat across seeds 42, 73 and 101.
5. Compare matched in-domain and zero-shot metrics.

**Supervised:** Random Forest, Extra Trees, Histogram Gradient Boosting, Logistic Regression.

**Novelty detection:** Isolation Forest, One-Class SVM, MLP reconstruction; trained on benign source traffic. Supervised thresholds maximise source validation F1; novelty thresholds use the 95th percentile of benign calibration scores.

**Extended experiments:** few-shot score stacking, CORAL covariance alignment, weighted joint retraining, target-only baselines and Gaussian noise sensitivity.

Random row splits and capped samples limit conclusions about operational generalisation. The source and target feature semantics are approximate.''')
elif page=='In-domain performance':
    hero('In-domain baseline','Performance on held-out source records')
    require(r,er); mode=feature_choice('in_feature'); d=r[(r.protocol=='in_domain')&(r.features==mode)]
    source=st.selectbox('Source dataset',['CICIDS2017','All','CICIDS2018','UNSW_NB15']); d=d if source=='All' else d[d.source==source]
    model_plot(d,metric_choice(d,'in_metric'),'in_domain')
elif page in ['CICIDS2017 zero-shot','All six directions']:
    primary=page=='CICIDS2017 zero-shot'; hero(page,'Strict zero-shot evaluation • no target fitting or threshold calibration')
    require(r,er); d=zero(feature_choice('zero_feature'),primary); require(d)
    targets=st.multiselect('Transfer directions',sorted(d.direction.unique()),default=sorted(d.direction.unique())); d=d[d.direction.isin(targets)]
    m=metric_choice(d,'zero_metric'); model_plot(d,m,'zero')
    h=d.pivot_table(index='model_name',columns='direction',values=m)
    chart(px.imshow(h,text_auto='.3f',aspect='auto',color_continuous_scale='Blues',title=METRICS[m]+' by transfer direction'),'heat')
elif page=='Paradigm comparison':
    hero('Supervised vs novelty detection','Compare individual models; exclude ensembles')
    require(r,er); mode=feature_choice('par_feature'); primary=st.radio('Scope',['Proposal directions','All six'],horizontal=True)=='Proposal directions'; d=individual(zero(mode,primary)); require(d)
    m=metric_choice(d,'par_metric'); per=d.groupby(['direction','paradigm','model'],as_index=False)[m].mean(); g=per.groupby(['direction','paradigm'],as_index=False)[m].mean()
    chart(px.bar(g,x='direction',y=m,color='paradigm',barmode='group',title='Equal-weight mean across individual models',labels={m:METRICS[m]}))
    table(g.round(4),'paradigm'); st.caption('Threshold calibration differs by paradigm. F1 also depends on target attack prevalence; inspect ROC-AUC and false-positive rate before drawing conclusions.')
elif page=='Generalisation gap':
    hero('Generalisation gap','Matched source, seed, model and feature representation')
    require(r,er); mode=feature_choice('gap_feature'); z=individual(zero(mode)); require(z); m=metric_choice(z,'gap_metric')
    keys=['source','seed','features','model']; b=r[r.protocol=='in_domain'][keys+[m]].rename(columns={m:'in_domain'}); g=z.merge(b,on=keys,validate='many_to_one'); require(g)
    g['zero_shot']=g[m]; g['gap']=g.in_domain-g.zero_shot
    out=g.groupby(['direction','model_name'],as_index=False)[['in_domain','zero_shot','gap']].mean()
    long=out.melt(id_vars=['direction','model_name'],value_vars=['in_domain','zero_shot'],var_name='setting',value_name='score')
    chart(px.bar(long,x='model_name',y='score',color='setting',facet_row='direction',barmode='group',height=680,title=METRICS[m]+' before and after transfer'))
    table(out.round(4),'generalisation_gap'); st.caption('Gap = in-domain minus zero-shot. Positive means a lower target score; for false-positive rate, lower is preferable. Negative gaps are retained.')
elif page=='Few-shot stacking':
    hero('Few-shot score stacking','Target labels train a meta-classifier; source models remain unchanged')
    require(r,er); d=r[r.protocol=='few_shot'].copy(); require(d); d['target_pct']=100*d.budget
    g=d.groupby(['features','target_pct'],as_index=False).agg(f1=('f1','mean'),runs=('f1','count'))
    chart(px.line(g,x='target_pct',y='f1',color='features',markers=True,title='Mean F1 by target label fraction')); table(g,'few_shot'); st.caption('Fractions refer to full target dataset size, capped by development pool size. Not zero-shot.')
elif page=='CORAL & limited labels':
    hero('Domain adaptation','Compare methods using matched held-out target data')
    require(ad,ed); d=ad.copy(); direction=st.selectbox('Direction',['All']+sorted(d.direction.unique())); d=d if direction=='All' else d[d.direction==direction]; m=metric_choice(d,'adapt_metric')
    base=d[d.protocol.isin(['matched_zero_shot','CORAL_unlabeled'])]; require(base)
    g=base.groupby(['model_name','protocol'],as_index=False)[m].mean(); chart(px.bar(g,x='model_name',y=m,color='protocol',barmode='group',title='Unlabelled CORAL versus matched source-only baseline'))
    fixed=d[d.protocol.isin(['target_only','source_target','CORAL_target']) & d.label_count.isin([25,125,250,500,2500])]; require(fixed)
    model=st.selectbox('Model',sorted(fixed.model_name.unique())); fixed=fixed[fixed.model_name==model]; g=fixed.groupby(['protocol','label_count'],as_index=False)[m].agg(mean='mean',runs='count'); chart(px.line(g,x='label_count',y='mean',color='protocol',markers=True,log_x=True,title='Fixed target-label budgets')); table(g,'adaptation'); st.caption('Target-only is a baseline, not evidence of source knowledge transfer. Run counts reveal missing budget combinations.')
elif page=='Noise robustness':
    hero('Noise sensitivity','Gaussian perturbations in scaled feature space')
    require(ad,ed); d=ad[ad.protocol.isin(['noise','matched_zero_shot'])]; require(d); g=d.groupby(['model_name','budget'],as_index=False).f1.mean(); chart(px.line(g,x='budget',y='f1',color='model_name',markers=True,title='Mean F1 versus noise standard deviation')); table(g,'noise'); st.caption('Only selected supervised models were tested; this cannot establish comparative paradigm noise robustness.')
elif page=='Distribution shift':
    hero('Distribution shift','Kolmogorov–Smirnov statistic for invariant features')
    require(sh,es); g=sh.groupby(['direction','feature'],as_index=False).ks.mean(); h=g.pivot(index='feature',columns='direction',values='ks'); chart(px.imshow(h,aspect='auto',text_auto='.2f',color_continuous_scale='Blues',title='Mean KS statistic by feature and direction')); table(g,'shift'); st.caption('Larger KS values indicate greater marginal distribution differences; they do not establish causality.')
elif page=='Research questions':
    hero('Research questions','Evidence from the two proposal-defined directions')
    require(r,er); mode=feature_choice('rq_feature'); d=individual(zero(mode)); require(d)
    st.subheader('RQ1 · How well do supervised models generalise?'); model_plot(d[d.paradigm=='Supervised'],'f1','rq1')
    st.subheader('RQ2 · How do learning paradigms compare?'); g=d.groupby(['direction','paradigm','model'],as_index=False)[['f1','auc']].mean().groupby(['direction','paradigm'],as_index=False)[['f1','auc']].mean(); table(g.round(4),'rq2'); chart(px.bar(g,x='direction',y='f1',color='paradigm',barmode='group'))
    st.subheader('RQ3 · Which paradigm is more robust to distribution shift?'); keys=['source','seed','features','model']; b=r[r.protocol=='in_domain'][keys+['f1','auc']].rename(columns={'f1':'source_f1','auc':'source_auc'}); q=d.merge(b,on=keys,validate='many_to_one'); require(q); q['f1_gap']=q.source_f1-q.f1; q['auc_gap']=q.source_auc-q.auc; table(q.groupby(['direction','paradigm'],as_index=False)[['f1','auc','f1_gap','auc_gap']].mean().round(4),'rq3'); st.write('Interpret absolute target performance together with the matched gaps. A small gap alone does not establish robustness when the source baseline is weak. Results are benchmark-specific, not a universal ranking.')
else:
    hero('Conclusions & recommendations','From benchmark evidence to responsible deployment')
    st.markdown('''### Research interpretation
High in-domain performance is not sufficient evidence of reliable cross-dataset detection. Compare source-only results before considering target-assisted improvements.

### Practical recommendations
- Validate on representative target traffic before operational deployment.
- Monitor false positives and changes in traffic distributions.
- Compare adaptation with a target-only baseline at identical label budgets.
- Use temporal or capture-group splits and independent external validation in future studies.

### Limitations
Random row-based splits, training caps, approximate feature harmonisation and different threshold calibration rules constrain interpretation. Noise testing covers selected supervised models only. The dashboard is an academic research visualisation, not a live attack detector.''')
