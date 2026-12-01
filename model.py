"""Kaggle cumulative modeling: validated additive recipe and archived diversity stage.

Run remotely with `node kaggle.mjs launch-api`. No credentials belong here.
"""
import os
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")

def audit_target_artifacts(probe=False, prepare=False):
    import os,sys,json,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    d=Path('artifacts/round52')/('preflight' if probe else '')
    s=json.loads((d/'summary.json').read_text());r=json.loads((d/'remote.json').read_text())
    digest=lambda text:hashlib.sha256(text.replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert digest(r['pipelineSource'])==r['pipeline_sha256']==s['code_sha256']
    assert s['round']==52 and s['split_seed']==42 and s['folds']==5 and s['source']['feature_matches_train']==s['source']['feature_matches_test']==0
    previous=json.loads(Path('artifacts/round44/summary.json').read_text());assert s['fingerprints']==previous['fingerprints']
    cfg=s['interaction_target_config'];assert len(cfg['keys'])==18 and len(set(map(tuple,cfg['keys'])))==18
    for k,v in dict(new_columns=54,parent_smoothing=50,child_smoothing=50,new_l2_multiplier=10,old_semantic_features=909,smooth_columns=150,support_columns=248,tail_columns=6,fixed_submission_weights=[.1,.25]).items():assert cfg[k]==v,(k,cfg[k])
    assert s['status']==('smoke_complete' if probe else 'complete')
    assert set(s['c1_progress'])==({'0'} if probe else set(map(str,range(5))))
    replay_error=0.;points=[]
    with np.load(d/'predictions.npz',allow_pickle=False) as z,np.load('artifacts/round42/predictions.npz',allow_pickle=False) as ref:
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(z[k],ref[k]),k
        y,fold=z['target'],z['fold'];expected=np.empty(len(y),dtype='int8')
        for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y)):expected[va]=f
        assert np.array_equal(fold,expected) and hashlib.sha256(fold.tobytes()).hexdigest()==s['fold_sha256']
        for f in range(1 if probe else 5):
            m=s['c1_progress'][str(f)];n=90000 if probe else int((fold!=f).sum())
            assert m['fit_rows']==n and m['device']=='cuda:0' and m['te_features']==54
            assert m['baseline_certificate']['max_kkt_residual']<1e-5
            assert len(m['inner_map_rows'])==len(m['inner_priors'])==5 and all(0<v<1 for v in m['inner_priors'])
            for block in ['design','smooth','support','tail','te']:
                mean=z[f'r52_state_f{f}_{block}_mean'];scale=z[f'r52_state_f{f}_{block}_scale']
                assert mean.shape==scale.shape and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale>0)
            for kind,width in [('control',404),('interaction_te',458)]:
                model=m['models'][kind]
                assert model['old_columns']==1069 and model['new_columns']==width and model['rows']==n
                assert model['max_kkt_residual']<1e-5 and model['final_objective']<=model['initial_objective']+1e-12
                assert model['new_l2_multiplier']==10 and not model['weighted']
                w=z[f'r52_state_f{f}_{kind}_coef'];bias=float(z[f'r52_state_f{f}_{kind}_bias'][0]);assert len(w)==1069+width
                for label,rows in [('foldval',5000 if probe else int((fold==f).sum())),('foldtest',5000 if probe else len(z['test_id']))]:
                    a=z[f'r52_{kind}_{label}_f{f}'];assert len(a)==rows and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
                    rec=np.zeros(32)
                    for j in range(5):
                        matrix=z[f'r52_audit_f{f}_{label}_{kind}_map{j}'];assert matrix.shape==(32,len(w)) and np.isfinite(matrix).all()
                        rec+=.2*expit(matrix@w+bias)
                    error=float(np.max(abs(rec-a[:32])));assert error<1e-6;replay_error=max(replay_error,error)
        if probe:
            m=s['c1_progress']['0'];p=s['resource_probe']
            sec=300+1.5*5*(m['fit_seconds']*559968/90000+m['query_seconds']*439976/10000)
            host=p['baseline_rss']+1.3*max(0,p['peak_rss']-p['baseline_rss'])*559968/90000
            core=1.3*8*559968*(1069+458+5)
            assert abs(sec-p['full_seconds_projection'])<1e-6 and abs(host-p['host_projection'])<1 and abs(core-p['gpu_core_projection'])<1
            passed=sec<=10800 and host<=.8*p['host_limit'] and core<=.8*p['gpu_total_bytes']
            assert bool(p['gate_passed'])==bool(passed)
        else:
            pr=json.loads(Path('artifacts/round52/preflight/remote.json').read_text());ps=json.loads(Path('artifacts/round52/preflight/summary.json').read_text())
            assert digest(pr['pipelineSource'])==s['code_sha256']==ps['code_sha256'] and ps['resource_probe']['gate_passed']
            for kind in ['control','interaction_te']:
                name='r52_'+kind;oof=z[name+'_oof'];test=z[name+'_test']
                assert np.isfinite(oof).all() and np.isfinite(test).all()
                for f in range(5):assert np.array_equal(oof[fold==f],z[f'{name}_foldval_f{f}'])
                assert np.array_equal(test,np.mean([z[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32'))
                points.append(dict(model=name,oof_auc=float(roc_auc_score(y,oof))))
            base=ref['r42_rank_mild_oof'];base_test=ref['r42_rank_mild_test'];base_auc=float(roc_auc_score(y,base))
            sample=pd.read_csv('data/sample_submission.csv');assert np.array_equal(sample.id,z['test_id']) and sample.id.is_unique
            locks=[];now=datetime.now(timezone.utc).isoformat()
            for weight in [.10,.25]:
                name='r52_te_w'+str(int(weight*100));oof=((1-weight)*base+weight*z['r52_interaction_te_oof']).astype('float32')
                test=((1-weight)*base_test+weight*z['r52_interaction_te_test']).astype('float32');auc=float(roc_auc_score(y,oof))
                deltas=[float(roc_auc_score(y[fold==f],oof[fold==f])-roc_auc_score(y[fold==f],base[fold==f])) for f in range(5)]
                point=dict(model=name,weight=weight,oof_auc=auc,gain=auc-base_auc,fold_deltas=deltas,fold_wins=sum(v>0 for v in deltas));points.append(point)
                filename='submission_'+name+'.csv'
                if prepare:
                    out=sample.copy();out['is_fraud']=test;out.to_csv(d/filename,index=False,float_format='%.10f')
                if prepare or s.get('target_submission_review'):
                    loaded=pd.read_csv(d/filename);assert loaded.columns.tolist()==['id','is_fraud'] and np.array_equal(loaded.id,z['test_id'])
                    assert np.max(abs(loaded.is_fraud-test))<1e-9 and loaded.is_fraud.between(0,1).all()
                    locks.append(dict(model=name,filename=filename,oof_auc=auc,weight=weight,sha256=hashlib.sha256((d/filename).read_bytes()).hexdigest(),
                        original_promotion_gate_passed=bool(auc-base_auc>=.00005 and point['fold_wins']>=4),research_only=True,
                        description=f'E56 exploratory cumulative hierarchical interaction TE; fixed{weight:.0%} addition to42; 5fold42 OOF{auc:.12f}; global public-OOF stack not nested. GPT2 Masaya Kawamata/Chris Deotte CC BY4; public-bank source credits retained in plan.'))
            if prepare:
                assert not s.get('target_submission_review'),'Already locked; audit instead of preparing again'
                s['target_submission_review']=dict(authorization='User requested target-encoding experiments and submissions, including exploratory trials',locked_before_public_scoring_at=now,
                    candidates=locks,maximum_submissions=2,selection='Both fixed10/25% additions, frozen before new CV; no leaderboard selection',secondary_outer_confirmation_performed=False)
                s['candidates']=locks;(d/'candidates.json').write_text(json.dumps(locks,indent=2))
            elif s.get('target_submission_review'):assert locks==s['target_submission_review']['candidates']
    audit=dict(verified_at=datetime.now(timezone.utc).isoformat(),source_and_folds_verified=True,max_sample_coefficient_replay_error=replay_error,
        full_fold_outputs_reconstructed=not probe,points=points,limitation='Coefficient/scaler replay covers32 rows per fold/query policy; all saved fold vectors checked. Full feature-map recomputation is not claimed.')
    s['target_audit']=audit;(d/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(audit))
    return audit


def audit_support_artifacts():
    """Verify frozen round38 and saved probabilities locally, without fitting."""
    import os,sys,json,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold,KFold
    d=Path('artifacts/round38')
    assert (d/'summary.json').exists(), 'Full support results have not been downloaded'
    s=json.loads((d/'summary.json').read_text(encoding='utf8'))
    r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    p=json.loads((d/'preflight/summary.json').read_text(encoding='utf8'))
    pr=json.loads((d/'preflight/remote.json').read_text(encoding='utf8'))
    digest=lambda text:hashlib.sha256(text.replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    code=digest(r['pipelineSource'])
    assert s['status']=='complete' and s['feature_release']=='C2' and s['split_seed']==42 and s['folds']==5
    assert code==s['code_sha256']==r['pipeline_sha256']==p['code_sha256']==pr['pipeline_sha256']==digest(pr['pipelineSource'])
    probe=p['resource_probe'];pc=p['c1_progress']['0']
    assert p['status']=='smoke_complete' and p['support_probe_audit'] and r['support_probe_acceptance']['code_sha256']==code
    assert probe==r['support_probe_acceptance']['resource_probe']
    seconds=300+1.5*5*(pc['fit_seconds']*559968/90000+pc['query_seconds']*439976/10000)
    gpu=1.3*8*559968*(pc['models']['support']['old_columns']+403)
    host=probe['baseline_rss']+1.3*max(0,probe['peak_rss']-probe['baseline_rss'])*559968/90000
    assert probe['gate_passed'] and probe['cuda_verified'] and probe['all_query_paths_finite']
    assert abs(seconds-probe['full_seconds_projection'])<1e-5 and 0<seconds<=10800
    assert abs(gpu-probe['full_core_memory_projection'])<1 and gpu<=.8*probe['gpu_total_bytes']
    assert abs(host-probe['host_projection'])<1 and host<=.8*probe['host_limit']
    cfg=s['response_support_config']
    for k,v in dict(keys=124,support_columns=248,semantic_features=909,smooth_columns=150,smoothing=50,added_l2_multiplier=10,outer_folds=5,outer_seed=42).items():
        assert cfg[k]==v,(k,cfg[k])
    assert cfg==p['response_support_config'] and s['response_smoothing']==[1,5,50]
    assert len(s['response_key_registry'])==len(set(s['response_key_registry']))==124
    assert s['response_key_registry']==p['response_key_registry']
    assert s['fingerprints']==p['fingerprints'] and s['source']['feature_matches_train']==s['source']['feature_matches_test']==0
    previous=json.loads(Path('artifacts/round33/summary.json').read_text(encoding='utf8'))
    assert previous['status']=='complete' and s['fingerprints']==previous['fingerprints']
    assert set(s['c1_progress'])==set(map(str,range(5)))
    names=['r38_'+k for k in ['control_full','control_matched','support_full','support_matched']]
    metrics=pd.read_csv(d/'experiments.csv').set_index('run_id')
    points=[]
    with np.load(d/'predictions.npz',allow_pickle=False) as z,np.load('artifacts/round37/predictions.npz',allow_pickle=False) as ref,np.load('artifacts/round33/predictions.npz',allow_pickle=False) as old:
        for k in ['train_id','test_id','target','fold']:
            assert np.array_equal(z[k],ref[k]) and np.array_equal(z[k],old[k]),k
        y,fold=z['target'],z['fold'];assert len(y)==699960 and int(y.sum())==11689
        assert np.array_equal(z['train_id'],np.arange(699960)) and np.array_equal(z['test_id'],np.arange(699960,999944))
        expected=np.empty(len(y),dtype='int8')
        for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y)):expected[va]=f
        assert np.array_equal(fold,expected)
        assert hashlib.sha256(fold.astype('int8').tobytes()).hexdigest()==s['fold_sha256']=='6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04'
        def valid(a,n):
            assert a.shape==(n,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
        for f in range(5):
            m=s['c1_progress'][str(f)];tr,va=fold!=f,fold==f;n=int(tr.sum())
            assert n==559968 and (m['features'],m['interaction_features'],m['support_features'],m['fit_rows'])==(909,150,248,n)
            assert m['device']=='cuda:0' and m['fit_seconds']>0 and m['query_seconds']>0
            b=m['baseline_certificate'];assert b['elastic'] and b['rows']==n and b['columns']==1069 and 0<=b['max_kkt_residual']<1e-5
            for kind,width in [('control',150),('support',398)]:
                c=m['models'][kind]
                for k,v in dict(rows=n,old_columns=1069,new_columns=width,backend='cupy',old_C=.02,old_l1_ratio=.5,new_l2_multiplier=10,weighted=False,weight_sum=n,effective_sample_size=n).items():assert c[k]==v,(f,kind,k)
                assert c['old_columns']+c['new_columns']<=1536 and c['iterations']>0
                assert 0<=c['max_kkt_residual']<1e-5 and c['final_objective']<=c['initial_objective']+1e-12
                assert np.isfinite([c['initial_objective'],c['final_objective']]).all() and 'CONVERGENCE' in c['solver_message']
                assert np.allclose([c['old_l1'],c['old_l2'],c['new_l2']],[25/n,25/n,250/n],atol=1e-14,rtol=0)
                assert c['class_weight_sums']==[int((y[tr]==0).sum()),int((y[tr]==1).sum())]
            inner=list(KFold(5,shuffle=True,random_state=s['encoding_seed']).split(np.zeros(n)))
            assert m['response_maps']==[dict(keys=124,training_rows=n-len(iv)) for _,iv in inner]
            for label,rows in [('foldval',int(va.sum())),('foldtest',299984)]:
                q=m['query_diagnostics'][label];u=q['unmatched_cells'];assert q['rows']==rows and q['response_cells']==rows*124
                assert set(u)=={'-1','0','1','2','3','4'} and all(isinstance(v,int) and 0<=v<=rows*124 for v in u.values())
                assert all(u[str(i)]>=u['-1'] for i in range(5))
                for name in names:valid(z[f'{name}_{label}_f{f}'],rows)
        for name in names+['r38_fixed_blend']:
            a,t=z[name+'_oof'],z[name+'_test'];valid(a,699960);valid(t,299984)
            if name!='r38_fixed_blend':
                for f in range(5):assert np.array_equal(a[fold==f],z[f'{name}_foldval_f{f}'])
                assert np.array_equal(t,np.mean([z[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32'))
            else:
                for suffix in ['_oof','_test']:assert np.array_equal(z[name+suffix],np.mean([z[k+suffix] for k in names],axis=0).astype('float32'))
            auc=float(roc_auc_score(y,a));fa=[float(roc_auc_score(y[fold==f],a[fold==f])) for f in range(5)]
            row=metrics.loc[name];assert row['status']=='complete' and abs(auc-float(row['oof_auc']))<1e-12
            assert np.allclose(fa,json.loads(row['fold_auc']),atol=1e-12,rtol=0)
            points.append(dict(model=name,oof_auc=auc,fold_auc=fa))
        control=z['r38_control_full_oof'];anchor=old['r33_smooth_control_oof']
        replay=dict(auc_delta=float(roc_auc_score(y,control)-roc_auc_score(y,anchor)),max_probability_error=float(np.max(abs(control-anchor))))
        assert abs(replay['auc_delta'])<=1e-6 and replay['max_probability_error']<=1e-4,replay
    report=dict(verified_at=datetime.now(timezone.utc).isoformat(),code_sha256=code,folds=5,all_cumulative_features_retained=True,resource_gate_recomputed=True,canonical_ids_and_folds_verified=True,fold_outputs_reconstructed=True,metrics=points,control_replay=replay,
        inference_evidence='Frozen executable source plus independently checked map logic; individual per-map probabilities and coefficients were not saved, so no numerical replay of those intermediate quantities is claimed.')
    s['support_model_audit']=report
    (d/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf8')
    print(json.dumps(report))
    return report


def audit_support_comparison(prepare=False):
    """Reconstruct round39 and lock eligible files; no local model fitting."""
    import os,sys,json,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    d=Path('artifacts/round39');s=json.loads((d/'summary.json').read_text(encoding='utf8'));r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    code=hashlib.sha256(r['pipelineSource'].replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert s['status']=='complete' and s['folds']==5 and s['split_seed']==42 and s['code_sha256']==r['pipeline_sha256']==code
    stores={n:np.load(f'artifacts/round{n}/predictions.npz',allow_pickle=False) for n in [10,11,12,14,20,21,22,37,38]}
    z=np.load(d/'predictions.npz',allow_pickle=False);y,fold=z['target'],z['fold']
    for n,a in stores.items():
        parent=json.loads(Path(f'artifacts/round{n}/summary.json').read_text(encoding='utf8'))
        assert parent['status']=='complete' and s['sources'][str(n)]['code_sha256']==parent['code_sha256']
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(z[k],a[k]),(n,k)
    for key,h in s['public_hashes'].items():assert hashlib.sha256(Path('data/public_gpt2',key+'.npy').read_bytes()).hexdigest()==h
    parent=json.loads(Path('artifacts/round37/summary.json').read_text(encoding='utf8'))
    assert parent['submission_acceptance']['accepted_champion']['model']=='r37_seedmean_mild'
    assert s['baseline_reference']==dict(round=37,model='r37_seedmean_mild',oof_auc=.9519859168831156,public_auc=.95224)
    members=['r38_'+k for k in ['control_full','control_matched','support_full','support_matched']]
    excluded=s['excluded_constant_paths'];viable=[k for k in members if k not in excluded]
    assert len(s['names'])==22+len(viable) and s['names'][22:]==viable
    for k in members:
        bad=[f for f in range(5) if np.ptp(stores[38][f'{k}_foldval_f{f}'])<=1e-8 or np.ptp(stores[38][f'{k}_foldtest_f{f}'])<=1e-8]
        assert bad==excluded.get(k,[])
    sources=[(12,'r12_elastic_verified'),(20,'r20_teacher_elastic'),(20,'r20_residual_control'),(20,'r20_distilled'),(10,'r10_glm_boost'),(11,'r11_e13_xgb_margin'),(14,'r14_realmlp')]
    extra=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm'];matrices={}
    ranklog=lambda a:logit(np.clip(rankdata(a,method='average')/(len(a)+1),1e-6,1-1e-6))
    maximum=0.;gradient_max=0.
    for suffix in ['_oof','_test']:
        base=stores[37]['r37_seedmean_mild'+suffix];assert np.array_equal(z['r39_champion'+suffix],base)
        cols=[stores[n][key+suffix] for n,key in sources]
        cols+=[expit(np.load('data/public_gpt2/'+('oof' if suffix=='_oof' else 'test')+'.npy',allow_pickle=False))]
        cols += [stores[22]['external_'+key+suffix] for key in extra]
        cols += [stores[37]['input_bank_'+key+suffix] for key in parent['expansion_sources']['models']]
        a=np.column_stack([ranklog(v) for v in cols]);assert a.shape[1]==21
        lm=.5*a[:,12]+.5*ranklog(stores[37]['input_lm7'+suffix])
        matrices[suffix]=np.column_stack([a,lm]+[ranklog(stores[38][key+suffix]) for key in viable])
        for member in members:
            tag=member[4:];v=stores[38][member+suffix];assert np.array_equal(z['r39_native_'+tag+suffix],v)
            for w in [.05,.10,.20]:
                key='r39_'+tag+'_'+str(int(w*100)).zfill(2)
                assert s['details'][key]['config']['weight']==w and s['details'][key]['config']['member']==member
                maximum=max(maximum,float(np.max(abs((1-w)*base+w*v-z[key+suffix]))))
    for kind,C in [('strong',.01),('mild',1.)]:
        key='r39_rank_'+kind;c=s['details'][key]['config'];assert c['C']==C and c['inputs']==s['names'] and len(c['fold_models'])==5
        a=matrices['_oof']
        for f,m in enumerate(c['fold_models']):
            tr,va=fold!=f,fold==f;assert m['fold']==f and m['fit_rows']==int(tr.sum())==559968
            mean,scale=a[tr].mean(0),a[tr].std(0);assert np.allclose(mean,m['scaler_mean'],atol=1e-10,rtol=0) and np.allclose(scale,m['scaler_scale'],atol=1e-10,rtol=0)
            w,b=np.array(m['coefficients']),m['intercept'];assert w.shape==(len(s['names']),) and np.isfinite(w).all() and np.isfinite(b)
            maximum=max(maximum,float(np.max(abs(expit(((a[va]-mean)/scale)@w+b)-z[key+'_oof'][va]))))
            train=(a[tr]-mean)/scale;res=expit(train@w+b)-y[tr]
            gradient_max=max(gradient_max,float(np.max(abs(train.T@res/len(res)+w/(C*len(res))))),abs(float(res.mean())))
        m=c['full_model'];mean,scale=a.mean(0),a.std(0)
        assert np.allclose(mean,m['scaler_mean'],atol=1e-10,rtol=0) and np.allclose(scale,m['scaler_scale'],atol=1e-10,rtol=0)
        w,b=np.array(m['coefficients']),m['intercept'];res=expit(((a-mean)/scale)@w+b)-y
        gradient_max=max(gradient_max,float(np.max(abs(((a-mean)/scale).T@res/len(res)+w/(C*len(res))))),abs(float(res.mean())))
        maximum=max(maximum,float(np.max(abs(expit(((matrices['_test']-mean)/scale)@w+b)-z[key+'_test']))))
    assert maximum<1e-7 and gradient_max<1e-6,(maximum,gradient_max)
    base=z['r39_champion_oof'];base_auc=float(roc_auc_score(y,base));assert abs(base_auc-.9519859168831156)<1e-12
    base_fold=[roc_auc_score(y[fold==f],base[fold==f]) for f in range(5)]
    metrics=pd.read_csv(d/'experiments.csv').set_index('run_id');points=[]
    assert len(s['details'])==19
    for key in s['details']:
        for suffix,n in [('_oof',699960),('_test',299984)]:
            a=z[key+suffix];assert a.shape==(n,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
        auc=float(roc_auc_score(y,z[key+'_oof']));fa=[float(roc_auc_score(y[fold==f],z[key+'_oof'][fold==f])) for f in range(5)]
        deltas=[v-b for v,b in zip(fa,base_fold)]
        assert abs(auc-metrics.loc[key,'oof_auc'])<1e-12 and np.allclose(fa,json.loads(metrics.loc[key,'fold_auc']),atol=1e-12,rtol=0)
        assert np.allclose(deltas,s['details'][key]['fold_deltas'],atol=1e-12,rtol=0)
        if key!='r39_champion':points.append(dict(model=key,oof_auc=auc,gain=auc-base_auc,fold_deltas=deltas,fold_wins=int(sum(v>0 for v in deltas))))
    eligible=sorted([p for p in points if p['gain']>=.00005 and p['fold_wins']>=4],key=lambda p:p['oof_auc'],reverse=True)
    selected=[];hashes=set()
    for p in eligible:
        h=hashlib.sha256(z[p['model']+'_test'].tobytes()).hexdigest()
        if h not in hashes:selected.append(p);hashes.add(h)
        if len(selected)==(1 if number==59 else 2):break
    if prepare:
        assert 'new_submission_review' not in s and not (d/'submissions.json').exists()
        candidates=[]
        for p in selected:
            filename='submission_'+p['model']+'.csv'
            pd.DataFrame(dict(id=z['test_id'],is_fraud=z[p['model']+'_test'])).to_csv(d/filename,index=False,float_format='%.10f')
            candidates.append(dict(model=p['model'],filename=filename,oof_auc=p['oof_auc'],research_only=True,sha256=hashlib.sha256((d/filename).read_bytes()).hexdigest(),description='E40/E32 cumulative support encoding and matched-map inference; '+p['model']+'; research5fold42, not fully nested; all22 accepted streams retained in stacks; public-source licenses and GPT2 attribution retained from round37'))
        s['new_submission_review']=dict(authorization='Existing user authorization to execute E40/E32 and submit qualifying improvements',research_meta_cv_only=True,locked_before_public_scoring_at=datetime.now(timezone.utc).isoformat(),minimum_gain=.00005,minimum_fold_wins=4,maximum_submissions=2,candidates=candidates,points=points)
        (d/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf8');s['candidates']=candidates
    if 'new_submission_review' in s:
        review=s['new_submission_review'];assert [p['model'] for p in selected]==[p['model'] for p in review['candidates']]
        assert review['minimum_gain']==.00005 and review['minimum_fold_wins']==4 and review['maximum_submissions']==2
        for p in review['candidates']:
            path=d/p['filename'];assert hashlib.sha256(path.read_bytes()).hexdigest()==p['sha256']
            csv=pd.read_csv(path);assert list(csv)==['id','is_fraud'] and np.array_equal(csv.id,z['test_id']) and csv.id.is_unique
            assert np.isfinite(csv.is_fraud).all() and csv.is_fraud.between(0,1).all() and np.max(abs(csv.is_fraud.to_numpy()-z[p['model']+'_test']))<=5.01e-11
    report=dict(verified_at=datetime.now(timezone.utc).isoformat(),code_sha256=code,max_prediction_error=maximum,max_fit_gradient=gradient_max,all_scalers_training_only=True,points=points)
    s['support_comparison_audit']=report;(d/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf8')
    print(json.dumps(report));return report


def audit_token_tail_artifacts(probe_only=False, number=44):
    """Verify E50 source, resource math, fold boundaries and saved outputs."""
    import os,sys,json,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold,StratifiedKFold,train_test_split
    assert number in (44,48)
    root=Path(f'artifacts/round{number}');d=root/'preflight' if probe_only else root
    s=json.loads((d/'summary.json').read_text(encoding='utf8'));r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    p=json.loads((root/'preflight/summary.json').read_text(encoding='utf8'));pr=json.loads((root/'preflight/remote.json').read_text(encoding='utf8'))
    digest=lambda x:hashlib.sha256(x.replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    code=digest(r['pipelineSource']);assert code==s['code_sha256']==r['pipeline_sha256']==p['code_sha256']==pr['pipeline_sha256']==digest(pr['pipelineSource'])
    assert s['status']==('smoke_complete' if probe_only else 'complete') and s['folds']==(0 if probe_only else 5) and s['split_seed']==42 and s['feature_release']=='C2'
    cfg=s['token_tail_config'];assert cfg==p['token_tail_config']
    for k,v in dict(fields=['amount_usd'],tails=[1,2],new_columns=6,support_columns=248,semantic_features=909,smooth_columns=150,new_l2_multiplier=10).items():assert cfg[k]==v
    assert cfg['tokenizer_revision']=='607a30d783dfa663caf39e06633721c8d4cfcd7e'
    q=p['resource_probe'];m=p['c1_progress']['0'];seconds=300+1.5*5*(m['fit_seconds']*559968/90000+m['query_seconds']*439976/10000)
    host=q['baseline_rss']+1.3*max(0,q['peak_rss']-q['baseline_rss'])*559968/90000;gpu=1.3*8*559968*(m['models']['tail']['old_columns']+m['models']['tail']['new_columns']+5)
    assert q['fit_rows']==90000 and q['query_rows']==10000 and abs(seconds-q['full_seconds_projection'])<1e-5 and abs(host-q['host_projection'])<1 and abs(gpu-q['gpu_core_projection'])<1
    passed=seconds<=10800 and host<=.8*q['host_limit'] and gpu<=.8*q['gpu_total_bytes'];assert passed==q['gate_passed']
    if not probe_only:assert passed and r['tail_probe_acceptance']['code_sha256']==code and r['tail_probe_acceptance']['resource_probe']==q
    old_s=json.loads(Path('artifacts/round38/summary.json').read_text());assert s['fingerprints']==old_s['fingerprints'] and s['source']['feature_matches_train']==s['source']['feature_matches_test']==0
    names=[f'r{number}_control_matched',f'r{number}_tail_matched']+([f'r{number}_control_countmatched',f'r{number}_tail_countmatched'] if number==48 else []);points=[];replay=None
    if number==48:
        assert s['count_matching_config']==p['count_matching_config'] and s['count_matching_config']['scale_both_successes_and_counts'] and s['count_matching_config']['coefficients_and_scalers_exported']
    with np.load(d/'predictions.npz',allow_pickle=False) as z,np.load('artifacts/round38/predictions.npz',allow_pickle=False) as old:
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(z[k],old[k])
        y,fold=z['target'],z['fold'];assert len(y)==699960 and int(y.sum())==11689
        expected=np.empty(len(y),dtype='int8')
        for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y)):expected[va]=f
        assert np.array_equal(fold,expected)
        assert set(s['c1_progress'])==set(map(str,range(1 if probe_only else 5)))
        def valid(a,n):assert a.shape==(n,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1)) and np.ptp(a)>1e-8
        for f in range(1 if probe_only else 5):
            tr=np.flatnonzero(fold!=f);va=np.flatnonzero(fold==f)
            if probe_only:tr=train_test_split(tr,train_size=90000,stratify=y[tr],random_state=20261115)[0]
            n=len(tr);m=s['c1_progress'][str(f)]
            for k,v in dict(fit_rows=n,features=909,smooth_features=150,support_features=248,tail_features=6,device='cuda:0').items():assert m[k]==v
            b=m['baseline_certificate'];assert b['elastic'] and b['rows']==n and b['columns']==1069 and b['max_kkt_residual']<1e-5
            for kind,width in [('control',398),('tail',404)]:
                c=m['models'][kind]
                for k,v in dict(rows=n,old_columns=1069,new_columns=width,backend='cupy',old_C=.02,old_l1_ratio=.5,new_l2_multiplier=10,weighted=False,weight_sum=n,effective_sample_size=n).items():assert c[k]==v
                assert c['old_columns']+c['new_columns']<=1536 and c['max_kkt_residual']<1e-5 and c['final_objective']<=c['initial_objective']+1e-12
                assert np.allclose([c['old_l1'],c['old_l2'],c['new_l2']],[25/n,25/n,250/n],atol=1e-14,rtol=0) and c['class_weight_sums']==[int((y[tr]==0).sum()),int((y[tr]==1).sum())]
            inner=list(KFold(5,shuffle=True,random_state=s['encoding_seed']).split(tr));assert m['inner_map_rows']==[len(ft) for ft,_ in inner]
            assert np.allclose(m['inner_priors'],[y[tr[ft]].mean() for ft,_ in inner],atol=1e-15,rtol=0)
            if number==48:
                state=m['count_matching_state'];reference=float(np.mean([len(ft) for ft,_ in inner]))
                assert state['reference_rows']==reference and state['map_rows']==n and abs(state['count_ratio']-reference/n)<1e-15
                assert all(np.isfinite(v) and v>0 for v in m['query_policy_seconds'].values())
                for kind,width in [('control',1467),('tail',1473)]:
                    coef=z[f'r48_state_f{f}_{kind}_coefficients'];bias=z[f'r48_state_f{f}_{kind}_intercept']
                    assert coef.shape==(width,) and bias.shape==(1,) and np.isfinite(coef).all() and np.isfinite(bias).all()
                for block,width in [('design',1069),('smooth',150),('support',248),('tail',6)]:
                    mean=z[f'r48_state_f{f}_{block}_mean'];scale=z[f'r48_state_f{f}_{block}_scale']
                    assert mean.shape==scale.shape==(width,) and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale>0)
            for label,rows in [('foldval',5000 if probe_only else len(va)),('foldtest',5000 if probe_only else 299984)]:
                assert m['queries'][label]==dict(rows=rows,maps=5,tail_columns=6)
                for name in names:valid(z[f'{name}_{label}_f{f}'],rows)
        if not probe_only:
            metrics=pd.read_csv(d/'experiments.csv').set_index('run_id')
            for name in names:
                a,t=z[name+'_oof'],z[name+'_test'];valid(a,699960);valid(t,299984)
                for f in range(5):assert np.array_equal(a[fold==f],z[f'{name}_foldval_f{f}'])
                assert np.array_equal(t,np.mean([z[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32'))
                auc=float(roc_auc_score(y,a));fa=[float(roc_auc_score(y[fold==f],a[fold==f])) for f in range(5)]
                assert abs(auc-metrics.loc[name,'oof_auc'])<1e-12 and np.allclose(fa,json.loads(metrics.loc[name,'fold_auc']),atol=1e-12,rtol=0)
                points.append(dict(model=name,oof_auc=auc,fold_auc=fa))
            a,b=z[f'r{number}_control_matched_oof'],old['r38_support_matched_oof'];replay=dict(auc_delta=float(roc_auc_score(y,a)-roc_auc_score(y,b)),max_probability_error=float(np.max(abs(a-b))))
            assert abs(replay['auc_delta'])<=1e-6 and replay['max_probability_error']<=1e-4,replay
    report=dict(verified_at=datetime.now(timezone.utc).isoformat(),code_sha256=code,probe_only=probe_only,resource_gate_passed=passed,full_seconds_projection=seconds,fold_and_source_contract_verified=True,metrics=points,control_replay=replay,
        numerical_evidence='Frozen-source optimizer certificates and saved fold-output reconstruction. Round48 exports compact coefficients/scalers; deterministic response maps still require remote reconstruction for full numerical inference replay.')
    s['token_tail_audit']=report;(d/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(report));return report


def review_token_tail_candidates(prepare=False):
    """Fixed incremental additions to the accepted bank; no local fitting."""
    audit_token_tail_artifacts()
    import os,sys,json,hashlib,ast
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from sklearn.metrics import roc_auc_score
    d=Path('artifacts/round44');s=json.loads((d/'summary.json').read_text(encoding='utf8'));r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    accepted=r['tail_probe_acceptance']['baseline_acceptance'];assert accepted['round']==42 and accepted['model']=='r42_rank_mild' and accepted['ref']==58392024 and accepted['public_auc']==.95225
    policy=json.loads(Path('artifacts/round44/preflight/review_policy.json').read_text(encoding='utf8'))
    source=Path('model.py').read_text(encoding='utf8');node=next(n for n in ast.parse(source).body if getattr(n,'name',None)=='review_token_tail_candidates')
    assert hashlib.sha256(ast.get_source_segment(source,node).encode()).hexdigest()==policy['algorithm_sha256']
    assert policy==r['tail_probe_acceptance']['review_policy'] and policy['baseline_sha256']==accepted['sha256'] and policy['weights']==[.05,.10,.20]
    bs=json.loads(Path('artifacts/round42/summary.json').read_text(encoding='utf8'));assert accepted==bs['submission_acceptance']['accepted_champion']
    assert hashlib.sha256(Path('artifacts/round42',accepted['filename']).read_bytes()).hexdigest()==accepted['sha256']
    with np.load(d/'predictions.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load('artifacts/round42/predictions.npz',allow_pickle=False) as z:
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(arrays[k],z[k])
        base,test=z[accepted['model']+'_oof'],z[accepted['model']+'_test']
    y,fold=arrays['target'],arrays['fold'];base_auc=float(roc_auc_score(y,base));assert abs(base_auc-accepted['research_oof_auc'])<1e-12
    base_fold=[roc_auc_score(y[fold==f],base[fold==f]) for f in range(5)];points=[];new_records=[]
    for member in ['r44_control_matched','r44_tail_matched']:
        auc=float(roc_auc_score(y,arrays[member+'_oof']));fa=[float(roc_auc_score(y[fold==f],arrays[member+'_oof'][fold==f])) for f in range(5)];delta=[float(v-b) for v,b in zip(fa,base_fold)]
        points.append(dict(model=member,member=member,weight=1.,oof_auc=auc,gain=auc-base_auc,fold_deltas=delta,fold_wins=int(sum(v>0 for v in delta))))
        for w in [.05,.10,.20]:
            key=member+'_w'+str(int(w*100)).zfill(2)
            for suffix,b in [('_oof',base),('_test',test)]:
                expected=((1-w)*b.astype('float64')+w*arrays[member+suffix].astype('float64')).astype('float32')
                if prepare:arrays[key+suffix]=expected
                else:assert np.array_equal(arrays[key+suffix],expected)
            auc=float(roc_auc_score(y,arrays[key+'_oof']));fa=[float(roc_auc_score(y[fold==f],arrays[key+'_oof'][fold==f])) for f in range(5)];delta=[float(v-b) for v,b in zip(fa,base_fold)]
            points.append(dict(model=key,member=member,weight=w,oof_auc=auc,gain=auc-base_auc,fold_deltas=delta,fold_wins=int(sum(v>0 for v in delta))))
            new_records.append(dict(run_id=key,status='complete',hypothesis='Fixed E50 addition to accepted42 bank',oof_auc=auc,fold_auc=json.dumps(fa),config=json.dumps(dict(member=member,weight=w,baseline=accepted))))
    def influence(v):
        pos,neg=v[y==1],v[y==0];sp,sn=np.sort(pos),np.sort(neg)
        return ((np.searchsorted(sn,pos,'left')+np.searchsorted(sn,pos,'right'))/(2*len(neg)),1-(np.searchsorted(sp,neg,'left')+np.searchsorted(sp,neg,'right'))/(2*len(pos)))
    base_ip,base_in=influence(base)
    for point in points:
        ip,inn=influence(arrays[point['model']+'_oof']);dp,dn=ip-base_ip,inn-base_in;se=float(np.sqrt(dp.var(ddof=1)/len(dp)+dn.var(ddof=1)/len(dn)))
        point['conditional_paired_95ci']=[point['gain']-1.96*se,point['gain']+1.96*se]
    eligible=sorted([p for p in points if p['gain']>=.00005 and p['fold_wins']>=4],key=lambda p:p['oof_auc'],reverse=True);selected=[];hashes=set()
    for p in eligible:
        h=hashlib.sha256(arrays[p['model']+'_test'].tobytes()).hexdigest()
        if h not in hashes:selected.append(p);hashes.add(h)
        if len(selected)==2:break
    if prepare:
        assert 'new_submission_review' not in s and not (d/'submissions.json').exists();candidates=[]
        for p in selected:
            filename='submission_'+p['model']+'.csv';pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[p['model']+'_test'])).to_csv(d/filename,index=False,float_format='%.10f')
            candidates.append(dict(model=p['model'],filename=filename,oof_auc=p['oof_auc'],research_only=True,sha256=hashlib.sha256((d/filename).read_bytes()).hexdigest(),description='E50 '+p['model']+'; cumulative909 C2+150 smooth+248 support+6 token-tail features,5fold42 matched-map inference; research blend, not fully nested. Public bank attribution retained from42.'))
        s['new_submission_review']=dict(authorization='User requested completing the experiment plan and qualifying submissions',research_meta_cv_only=True,locked_before_public_scoring_at=datetime.now(timezone.utc).isoformat(),minimum_gain=.00005,minimum_fold_wins=4,maximum_submissions=2,baseline=accepted,candidates=candidates,points=points,
            requires_secondary_outer_validation=any(p['member']=='r44_tail_matched' for p in selected))
        s['candidates']=candidates;s['ensemble_review']=dict(baseline=accepted,weights=[.05,.10,.20],native_outputs_preserved=True)
        temporary=d/'predictions.review.npz';np.savez_compressed(temporary,**arrays);os.replace(temporary,d/'predictions.npz')
        pd.concat([pd.read_csv(d/'experiments.csv'),pd.DataFrame(new_records)],ignore_index=True).to_csv(d/'experiments.csv',index=False)
        (d/'candidates.json').write_text(json.dumps(candidates,indent=2))
    review=s['new_submission_review'];assert review['baseline']==accepted and [p['model'] for p in selected]==[p['model'] for p in review['candidates']]
    assert review['minimum_gain']==.00005 and review['minimum_fold_wins']==4 and review['maximum_submissions']==2
    for c in review['candidates']:
        path=d/c['filename'];assert hashlib.sha256(path.read_bytes()).hexdigest()==c['sha256'];csv=pd.read_csv(path)
        assert list(csv)==['id','is_fraud'] and np.array_equal(csv.id,arrays['test_id']) and csv.id.is_unique and np.isfinite(csv.is_fraud).all() and csv.is_fraud.between(0,1).all() and np.max(abs(csv.is_fraud.to_numpy()-arrays[c['model']+'_test']))<=5.01e-11
    s['token_tail_ensemble_audit']=dict(verified_at=datetime.now(timezone.utc).isoformat(),fixed_blends_reconstructed=True,baseline=accepted,points=points)
    (d/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(dict(points=points,candidates=review['candidates'],requires_repeat=review['requires_secondary_outer_validation'])));return s['token_tail_ensemble_audit']


def prepare_countmatched_inputs():
    """Assemble the frozen E54 review inputs after complete source48 audits."""
    import os,sys,ast,json,copy,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np
    out=Path('artifacts/round51');old=Path('artifacts/round50');raw=Path('artifacts/round48')
    policy=json.loads((out/'policy.json').read_text(encoding='utf-8'))
    names=['run_saved_prediction_ensembles','audit_multisource_artifacts','prepare_countmatched_inputs']
    tree=ast.parse(Path('model.py').read_text(encoding='utf-8'));algorithm='\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
    assert hashlib.sha256(algorithm.encode()).hexdigest()==policy['algorithm_sha256'],'Frozen E54 review algorithm changed'
    assert policy['base_members']==33 and policy['new_members']==['count_control','count_tail'] and policy['C']==1. and policy['probability_blends']['weights']==[.05,.1,.2]
    source=json.loads((raw/'summary.json').read_text(encoding='utf-8'));manifest=json.loads((raw/'remote.json').read_text(encoding='utf-8'))
    assert source['status']=='complete' and source['folds']==5 and source['split_seed']==42 and len(source['c1_progress'])==5
    assert source['token_tail_audit']['code_sha256']==source['code_sha256']==manifest['pipeline_sha256'] and source['token_tail_audit']['resource_gate_passed'] and len(source['token_tail_audit']['metrics'])==4
    parent=json.loads((old/'summary.json').read_text(encoding='utf-8'));assert parent['status']=='complete' and parent['multisource_audit']['max_prediction_error']<1e-7 and len(parent['names'])==33
    accepted=json.loads(Path('artifacts/round42/summary.json').read_text(encoding='utf-8'))['submission_acceptance']['accepted_champion']
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(Path('artifacts/round42',accepted['filename']))==accepted['sha256']==policy['accepted_baseline']['csv_sha256']
    if (out/'input_audit.json').exists():
        proof=json.loads((out/'input_audit.json').read_text(encoding='utf-8'));spec=json.loads((out/'input_sources.json').read_text(encoding='utf-8'))
        assert digest(out/'external_inputs.npz')==proof['archive_sha256'] and spec['selection']==policy
        for item in spec['files']:assert digest(out/item['local'])==item['sha256']
        print(json.dumps(dict(existing_inputs_verified=True,archive_sha256=proof['archive_sha256'])));return proof
    assert not (out/'remote.json').exists() and not (out/'summary.json').exists()
    spec=copy.deepcopy(json.loads((old/'input_sources.json').read_text(encoding='utf-8')))
    for item in spec['files']:item['local']=os.path.relpath((old/item['local']).resolve(),out.resolve())
    spec.update(created_at=datetime.now(timezone.utc).isoformat(),phase='input_audit_complete_before_stack_scores',selection=policy)
    with np.load(old/'external_inputs.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load(raw/'predictions.npz',allow_pickle=False) as z:
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(z[k],arrays[k])
        for kind in ['control','tail']:
            name='count_'+kind;model='r48_'+kind+'_countmatched'
            for suffix in ['_oof','_test']:
                v=z[model+suffix];assert v.shape==arrays['train_id' if suffix=='_oof' else 'test_id'].shape and np.isfinite(v).all() and np.all((v>=0)&(v<=1)) and np.ptp(v)>1e-8
                arrays[name+suffix]=v
            spec['models'].append(dict(name=name,family='glm',units='probability',kernel='abishpius/credit-fraud-count-matched-cv/'+str(manifest['executionVersion']),code_sha256=source['code_sha256'],training='Actual outer fit, inner-only response features, exact probe/full source',inference='One full response map with sums/counts scaled to mean inner-map rows; same fitted coefficients as matched-map counterpart'))
            spec['retained_models'].append(name)
            spec['files'].append(dict(dataset='abishpius/credit-fraud-count-matched-cv/'+str(manifest['executionVersion']),fileName='predictions.npz',local=os.path.relpath((raw/'predictions.npz').resolve(),out.resolve()),model=name,kind='archive',version=manifest['executionVersion'],bytes=(raw/'predictions.npz').stat().st_size,sha256=digest(raw/'predictions.npz'),oof_key=model+'_oof',test_key=model+'_test'))
    assert len(spec['retained_models'])==13 and spec['retained_models'][-2:]==policy['new_members']
    for item in spec['files']:assert digest(out/item['local'])==item['sha256']
    np.savez_compressed(out/'external_inputs.tmp.npz',**arrays);(out/'external_inputs.tmp.npz').replace(out/'external_inputs.npz')
    proof=dict(verified_at=datetime.now(timezone.utc).isoformat(),archive_sha256=digest(out/'external_inputs.npz'),all_file_hashes_verified=True,canonical_ids_folds_verified=True,count_parent_audited=True,retained=spec['retained_models'],algorithm_sha256=policy['algorithm_sha256'])
    (out/'input_sources.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8');(out/'input_audit.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(archive_sha256=proof['archive_sha256'],total_stack_members=35,input_quality_gate_passed=True)));return proof


def evaluate_low_risk_zones():
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    checks = ['cvv_retry_count','prior_disputes','is_foreign_transaction','is_new_merchant',
              'used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
    columns = ['id','merchant_risk_score','velocity_score',*checks]
    train = pd.read_csv('data/train.csv',usecols=[*columns,'is_fraud'])
    archive = np.load('artifacts/round42/predictions.npz',allow_pickle=False)
    y = archive['target']
    base = archive['r42_rank_mild_oof']
    assert np.array_equal(train.id,archive['train_id']) and np.array_equal(train.is_fraud,y)
    assert np.isfinite(train[columns].to_numpy(dtype='float64')).all()

    def encode(frame):
        risk = np.searchsorted(np.arange(82)*.5,frame.merchant_risk_score)
        velocity = np.searchsorted(np.arange(22)*.5,frame.velocity_score)
        return risk,velocity,(frame[checks]==0).all(axis=1).to_numpy()

    def mask(data,rules):
        r,v,c = data
        hit = np.zeros(len(r),dtype=bool)
        for family,i,j in rules:
            rows = r<=i
            if family:
                rows &= v<=j
            if family==2:
                rows &= c
            hit |= rows
        return hit

    def learn(data,labels):
        r,v,clean = data
        rules = []
        for family in range(3):
            eligible = clean if family==2 else np.ones(len(r),dtype=bool)
            bins = r if family==0 else r*23+v
            def cumulative(rows):
                distribution = np.bincount(bins[rows&eligible],minlength=83*(23 if family else 1))
                if family==0:
                    return distribution.cumsum()[:,None]
                return distribution.reshape(83,23).cumsum(0).cumsum(1)
            fraud = cumulative(labels==1)
            totals = cumulative(np.ones(len(r),dtype=bool))
            additional = cumulative(~mask(data,rules))
            width = 21 if family else 1
            expanded = fraud[1:82,1:22] if family else fraud[1:82]
            gain = np.where((expanded==0)&(totals[:81,:width]>=2000),additional[:81,:width],0)
            i,j = np.unravel_index(gain.argmax(),gain.shape)
            if gain[i,j]>0:
                rules.append((family,int(i),int(j)))
        return rules

    def demote(scores,zone):
        # A gap between the two score ranges preserves the ordering within each group.
        return (scores.astype('float64')+2*(~zone))/3

    data = encode(train)
    oof = {}
    zones = {}
    results = {}
    for seed in (42,20261104):
        if seed!=42 and not results['42']['primary_pass']:
            break
        split = StratifiedKFold(5,shuffle=True,random_state=seed)
        p = np.empty(len(y))
        all_zones = np.zeros(len(y),dtype=bool)
        folds = []
        for k,(tr,va) in enumerate(split.split(y,y)):
            if seed==42:
                assert np.array_equal(va,np.flatnonzero(archive['fold']==k))
            rules = learn(tuple(col[tr] for col in data),y[tr])
            assert y[tr][mask(tuple(col[tr] for col in data),rules)].sum()==0
            hit = mask(tuple(col[va] for col in data),rules)
            all_zones[va] = hit
            p[va] = demote(base[va],hit)
            folds.append(dict(rules=rules,coverage=int(hit.sum()),demoted_frauds=int(y[va][hit].sum()),
                              gain=float(roc_auc_score(y[va],p[va])-roc_auc_score(y[va],base[va]))))
        auc = float(roc_auc_score(y,p))
        gain = auc-float(roc_auc_score(y,base))
        wins = sum(r['gain']>0 for r in folds)
        pos,neg = y==1,y==0
        def placements(scores,rows,reference):
            s = np.sort(scores[reference])
            return (np.searchsorted(s,scores[rows],side='left')+np.searchsorted(s,scores[rows],side='right'))/(2*len(s))
        dp = placements(p,pos,neg)-placements(base,pos,neg)
        dn = placements(base,neg,pos)-placements(p,neg,pos)
        assert abs(dp.mean()-gain)<1e-12 and abs(dn.mean()-gain)<1e-12
        radius = 1.96*np.sqrt(dp.var(ddof=1)/len(dp)+dn.var(ddof=1)/len(dn))
        missed = base[pos]<np.sort(base)[int(.9*len(base))]
        results[str(seed)] = dict(auc=auc,gain=gain,fold_wins=wins,folds=folds,
            primary_pass=gain>=.00005 and wins>=4,paired_fixed_ci95=[gain-radius,gain+radius],
            missed_fraud_contribution=float(dp[missed].sum()/len(dp)))
        oof[f'zone_{seed}_oof'] = p
        zones[f'zone_{seed}_mask'] = all_zones
    results['eligible'] = results['42']['primary_pass'] and results['20261104']['gain']>0
    out = Path('artifacts/e73')
    out.mkdir(exist_ok=True)
    test_scores = {}
    if results['eligible']:
        test = pd.read_csv('data/test.csv',usecols=columns)
        assert np.array_equal(test.id,archive['test_id'])
        rules = learn(data,y)
        hit = mask(encode(test),rules)
        p = demote(archive['r42_rank_mild_test'],hit)
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        results['test'] = dict(rules=rules,coverage=int(hit.sum()))
        test_scores = dict(zone_test=p,test_id=archive['test_id'])
    np.savez_compressed(out/'predictions.npz',**oof,**zones,**test_scores,train_id=archive['train_id'],target=y,fold=archive['fold'])
    (out/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results))


def evaluate_soft_rank_stack():
    import json,hashlib,time
    from pathlib import Path
    import numpy as np
    import sklearn
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    started = time.monotonic()
    d=Path('artifacts/round42');s=json.loads((d/'summary.json').read_text(encoding='utf8'));r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    code=hashlib.sha256(r['pipelineSource'].replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert s['status']=='complete' and s['folds']==5 and s['split_seed']==42 and code==s['code_sha256']==r['pipeline_sha256']
    spec=json.loads((d/'input_sources.json').read_text(encoding='utf8'));proof=json.loads((d/'input_audit.json').read_text(encoding='utf8'));assert spec==s['expansion_sources']
    assert hashlib.sha256((d/'external_inputs.npz').read_bytes()).hexdigest()==proof['archive_sha256']
    for item in spec['files']:assert hashlib.sha256((d/item['local']).read_bytes()).hexdigest()==item['sha256']
    z=np.load(d/'predictions.npz',allow_pickle=False);ext=np.load(d/'external_inputs.npz',allow_pickle=False)
    stores={n:np.load(f'artifacts/round{n}/predictions.npz',allow_pickle=False) for n in [10,11,12,14,20,21,22,37]}
    for n,a in stores.items():
        p=json.loads(Path(f'artifacts/round{n}/summary.json').read_text(encoding='utf8'));assert p['status']=='complete' and p['code_sha256']==s['sources'][str(n)]['code_sha256']
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(a[k],z[k]) and np.array_equal(ext[k],z[k])
    y,fold=z['target'],z['fold'];assert len(y)==699960 and int(y.sum())==11689
    parent=json.loads(Path('artifacts/round37/summary.json').read_text(encoding='utf8'))
    sources=[(12,'r12_elastic_verified'),(20,'r20_teacher_elastic'),(20,'r20_residual_control'),(20,'r20_distilled'),(10,'r10_glm_boost'),(11,'r11_e13_xgb_margin'),(14,'r14_realmlp')]
    groups=['glm','glm','boosted_tree','boosted_tree','boosted_tree','boosted_tree','neural','lm','ebm','ebm','glm','glm','lm','boosted_tree','boosted_tree','boosted_tree','neural','ebm','boosted_tree','tree','neural','lm']
    groups += [next(m['family'] for m in spec['models'] if m['name']==k) for k in spec['retained_models']]
    assert s['families']==groups and s['names']==parent['details']['r37_seedmean_mild']['config']['inputs']+spec['retained_models']
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    raw = {}
    for suffix in ('_oof', '_test'):
        cols = [stores[n][k+suffix] for n,k in sources]
        cols += [expit(np.load('data/public_gpt2/'+suffix[1:]+'.npy'))]
        cols += [stores[22]['external_'+k+suffix] for k in ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']]
        cols += [stores[37]['input_bank_'+k+suffix] for k in parent['expansion_sources']['models']]
        cols += [stores[37]['input_lm7'+suffix]]
        for k in spec['retained_models']:
            assert np.array_equal(z['input_'+k+suffix],ext[k+suffix])
            cols.append(ext[k+suffix])
        assert len(cols) == 30 and all(np.isfinite(v).all() for v in cols)
        raw[suffix] = np.column_stack([rankdata(v,method='average')/(len(v)+1) for v in cols])
    champion = z['r42_rank_mild_oof']
    archived_test = z['r42_rank_mild_test']
    secondary = np.empty_like(fold)
    for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261104).split(y,y)):
        secondary[va] = f
    actuals = {}
    with threadpool_limits(limits=2):
        for name in ('control','soft'):
            matrices = {}
            for suffix,ranks in raw.items():
                matrix = (logit(np.clip(ranks,1e-6,1-1e-6)) if name == 'control'
                          else np.log((ranks+.125)/(1-ranks+.125)))
                matrix[:,21] = .5*(matrix[:,12]+matrix[:,21])
                matrices[suffix] = matrix
            X = matrices['_oof']
            if name == 'control':
                state = s['details']['r42_rank_mild']['config']['full_model']
                scores = (matrices['_test']-state['scaler_mean'])/state['scaler_scale']
                test = expit(scores@state['coefficients']+state['intercept'])
                test_error = float(np.max(abs(archived_test-test)))
                assert test_error < 1e-7, ('Round 42 test replay',test_error)
            for label,split in [('primary',fold),('secondary',secondary)]:
                oof = np.empty_like(champion)
                for f in range(5):
                    va = split == f
                    model_state = s['details']['r42_rank_mild']['config']['fold_models'][f]
                    if label == 'primary' and name == 'control':
                        mean, scale = np.asarray(model_state['scaler_mean']), np.asarray(model_state['scaler_scale'])
                        oof[va] = expit(((X[va]-mean)/scale)@model_state['coefficients']+model_state['intercept'])
                    else:
                        scaler = StandardScaler().fit(X[~va])
                        model = LogisticRegression(C=1,solver='newton-cholesky',max_iter=300,tol=1e-9)
                        model.fit(scaler.transform(X[~va]),y[~va])
                        assert model.n_iter_.max() < model.max_iter
                        oof[va] = model.predict_proba(scaler.transform(X[va]))[:,1]
                if label == 'primary' and name == 'control':
                    oof_error = float(np.max(abs(champion-oof)))
                    assert oof_error < 1e-7, ('Round 42 OOF replay',oof_error)
                    oof = champion
                actuals[name+'_'+label] = oof
            if name == 'soft':
                scaler = StandardScaler().fit(X)
                model = LogisticRegression(C=1,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(scaler.transform(X),y)
                assert model.n_iter_.max() < model.max_iter
                actuals['soft_test'] = model.predict_proba(scaler.transform(matrices['_test']))[:,1].astype('float32')
    report = {}
    for label,split in [('primary',fold),('secondary',secondary)]:
        a,b = (actuals[name+'_'+label] for name in ('control','soft'))
        deltas = [float(roc_auc_score(y[split==f],b[split==f])-roc_auc_score(y[split==f],a[split==f])) for f in range(5)]
        base,auc = (float(roc_auc_score(y,v)) for v in (a,b))
        report[label] = dict(auc=auc,baseline=base,gain=auc-base,fold_deltas=deltas,fold_wins=sum(d>0 for d in deltas))
    before,after = (actuals[k+'_primary'] for k in ('control','soft'))
    def paired_auc_components(v):
        pos, neg = v[y==1], v[y==0]
        s_pos, s_neg = np.sort(pos), np.sort(neg)
        fraud = (np.searchsorted(s_neg,pos,'left')+np.searchsorted(s_neg,pos,'right'))/(2*len(neg))
        legitimate = 1-(np.searchsorted(s_pos,neg,'left')+np.searchsorted(s_pos,neg,'right'))/(2*len(pos))
        return fraud, legitimate
    fraud_before, legit_before = paired_auc_components(before)
    fraud_after, legit_after = paired_auc_components(after)
    delta, legit_delta = fraud_after-fraud_before, legit_after-legit_before
    missed = champion[y==1] < np.sort(champion)[int(.9*len(y))]
    assert abs(delta.mean()-report['primary']['gain']) < 1e-12
    radius = 1.96*np.sqrt(delta.var(ddof=1)/len(delta)+legit_delta.var(ddof=1)/len(legit_delta))
    report['paired_fixed_prediction_ci95'] = [float(delta.mean()-radius),float(delta.mean()+radius)]
    report['missed_fraud'] = dict(rows=int(missed.sum()),auc_contribution=float(delta[missed].sum()/len(delta)))
    report['control_replay'] = dict(oof_max_error=oof_error,test_max_error=test_error)
    report['versions'] = dict(numpy=np.__version__,sklearn=sklearn.__version__)
    report['seconds'] = time.monotonic()-started
    report['passes'] = report['primary']['gain']>=.00005 and report['primary']['fold_wins']>=4 and report['secondary']['gain']>0
    out=Path('artifacts/e70');out.mkdir(exist_ok=True)
    np.savez_compressed(out/'predictions.npz',**actuals,train_id=z['train_id'],test_id=z['test_id'],target=y,fold=fold,secondary_fold=secondary)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report))
    return report


def audit_multisource_artifacts(prepare=False, number=42):
    """Independent E48/E49 saved-prediction arithmetic, without local fitting."""
    import os,sys,json,hashlib,ast
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    assert number in (42,47,50,51,59)
    prefix=f'r{number}_'
    d=Path(f'artifacts/round{number}');s=json.loads((d/'summary.json').read_text(encoding='utf8'));r=json.loads((d/'remote.json').read_text(encoding='utf8'))
    code=hashlib.sha256(r['pipelineSource'].replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert s['status']=='complete' and s['folds']==5 and s['split_seed']==42 and code==s['code_sha256']==r['pipeline_sha256']
    spec=json.loads((d/'input_sources.json').read_text(encoding='utf8'));proof=json.loads((d/'input_audit.json').read_text(encoding='utf8'));assert spec==s['expansion_sources']
    if number==51:
        policy=json.loads((d/'policy.json').read_text(encoding='utf-8'));tree=ast.parse(Path('model.py').read_text(encoding='utf-8'))
        names=['run_saved_prediction_ensembles','audit_multisource_artifacts','prepare_countmatched_inputs']
        algorithm='\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
        assert hashlib.sha256(algorithm.encode()).hexdigest()==policy['algorithm_sha256']==proof['algorithm_sha256'] and spec['selection']==policy
    assert hashlib.sha256((d/'external_inputs.npz').read_bytes()).hexdigest()==proof['archive_sha256']
    for item in spec['files']:assert hashlib.sha256((d/item['local']).read_bytes()).hexdigest()==item['sha256']
    z=np.load(d/'predictions.npz',allow_pickle=False);ext=np.load(d/'external_inputs.npz',allow_pickle=False)
    stores={n:np.load(f'artifacts/round{n}/predictions.npz',allow_pickle=False) for n in [10,11,12,14,20,21,22,37]+([42] if number in (47,50,51,59) else [])+([47] if number in (50,51) else [])+([48,50] if number==51 else [])}
    for n,a in stores.items():
        p=json.loads(Path(f'artifacts/round{n}/summary.json').read_text(encoding='utf8'));assert p['status']=='complete' and p['code_sha256']==s['sources'][str(n)]['code_sha256']
        for k in ['train_id','test_id','target','fold']:assert np.array_equal(a[k],z[k]) and np.array_equal(ext[k],z[k])
    y,fold=z['target'],z['fold'];assert len(y)==699960 and int(y.sum())==11689
    parent=json.loads(Path('artifacts/round37/summary.json').read_text(encoding='utf8'));matrices={}
    sources=[(12,'r12_elastic_verified'),(20,'r20_teacher_elastic'),(20,'r20_residual_control'),(20,'r20_distilled'),(10,'r10_glm_boost'),(11,'r11_e13_xgb_margin'),(14,'r14_realmlp')]
    groups=['glm','glm','boosted_tree','boosted_tree','boosted_tree','boosted_tree','neural','lm','ebm','ebm','glm','glm','lm','boosted_tree','boosted_tree','boosted_tree','neural','ebm','boosted_tree','tree','neural','lm']
    groups += [next(m['family'] for m in spec['models'] if m['name']==k) for k in spec['retained_models']]
    assert s['families']==groups and s['names']==parent['details']['r37_seedmean_mild']['config']['inputs']+spec['retained_models']
    ranklog=lambda a:logit(np.clip(rankdata(a,method='average')/(len(a)+1),1e-6,1-1e-6))
    for key,h in s['public_hashes'].items():assert hashlib.sha256(Path('data/public_gpt2',key+'.npy').read_bytes()).hexdigest()==h
    for suffix in ['_oof','_test']:
        assert np.array_equal(z[prefix+'champion'+suffix],stores[42]['r42_rank_mild'+suffix] if number in (47,50,51,59) else stores[37]['r37_seedmean_mild'+suffix])
        cols=[stores[n][k+suffix] for n,k in sources]+[expit(np.load('data/public_gpt2/'+('oof' if suffix=='_oof' else 'test')+'.npy'))]
        cols += [stores[22]['external_'+k+suffix] for k in ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']]
        cols += [stores[37]['input_bank_'+k+suffix] for k in parent['expansion_sources']['models']]
        a=np.column_stack([ranklog(v) for v in cols]);assert a.shape[1]==21
        lm=.5*a[:,12]+.5*ranklog(stores[37]['input_lm7'+suffix]);added=[]
        for k in spec['retained_models']:
            assert np.array_equal(z['input_'+k+suffix],ext[k+suffix]);added.append(ranklog(ext[k+suffix]))
        matrices[suffix]=np.column_stack([a,lm]+added)
    maximum=0.;kkt_max=0.;fit_diagnostics={}
    recipes=[('rank_strong',.01,'standard'),('rank_mild',1.,'standard'),('family',.01,'family'),('nonnegative',.01,'nonnegative')] if number==42 else [('rank_mild',1.,'standard'),('secondary_baseline',1.,'standard'),('secondary_expanded',1.,'standard')]
    for tag,C,variant in recipes:
        key=prefix+tag;c=s['details'][key]['config'];width={47:30,50:32,51:33,59:30}[number] if number in (47,50,51,59) and tag=='secondary_baseline' else len(groups)
        assert c['C']==C and c['variant']==variant and c['inputs']==s['names'][:width] and c['families']==groups[:width] and len(c['fold_models'])==5
        split=z['secondary_fold'] if number in (47,50,51,59) and tag.startswith('secondary_') else fold
        X=matrices['_oof'][:,:width];expected_factor=np.array([1/np.sqrt(groups.count(g)) for g in groups]) if variant=='family' else np.ones(width)
        for f,m in list(enumerate(c['fold_models']))+[(None,c['full_model'])]:
            tr=np.ones(len(y),dtype=bool) if f is None else split!=f;va=None if f is None else split==f
            assert m['fit_rows']==int(tr.sum()) and (f is None or m['fold']==f)
            mean,scale=X[tr].mean(0),X[tr].std(0);assert np.allclose(mean,m['scaler_mean'],atol=1e-10,rtol=0) and np.allclose(scale,m['scaler_scale'],atol=1e-10,rtol=0)
            assert np.allclose(expected_factor,m['feature_multipliers'],atol=1e-14,rtol=0)
            w,b=np.array(m['coefficients']),m['intercept'];assert w.shape==(width,) and np.isfinite(w).all() and np.isfinite(b)
            D=(X[tr]-mean)/scale*expected_factor;res=expit(D@w+b)-y[tr];g=D.T@res/len(res)+w/(C*len(res))
            if variant=='nonnegative':
                assert np.all(w>=0);kkt=float(max(np.max(np.where(w>1e-10,abs(g),np.maximum(-g,0))),abs(res.mean())))
            else:kkt=float(max(np.max(abs(g)),abs(res.mean())))
            kkt_max=max(kkt_max,kkt)
            query=matrices['_test'][:,:width] if f is None else X[va];expected=expit(((query-mean)/scale*expected_factor)@w+b)
            actual=z[key+'_test'] if f is None else z[key+'_oof'][va];maximum=max(maximum,float(np.max(abs(expected-actual))))
        fit_diagnostics[key]=dict(effective_standardized_coefficient_l1=float(np.sum(abs(w*expected_factor))),negative_coefficients=int(np.sum(w<0)))
        if variant!='standard':
            for suffix in ['_oof','_test']:assert np.array_equal(z[key+'_half'+suffix],(.5*z[prefix+'champion'+suffix]+.5*z[key+suffix]).astype('float32'))
    assert maximum<1e-7 and kkt_max<1e-6,(maximum,kkt_max)
    base=z[prefix+'champion_oof'];base_auc=float(roc_auc_score(y,base));assert abs(base_auc-(.9520445786337849 if number in (47,50,51,59) else .9519859168831156))<1e-12
    base_fold=[roc_auc_score(y[fold==f],base[fold==f]) for f in range(5)];metrics=pd.read_csv(d/'experiments.csv').set_index('run_id');points=[]
    def influence(v):
        pos,neg=v[y==1],v[y==0];sp,sn=np.sort(pos),np.sort(neg)
        return ((np.searchsorted(sn,pos,'left')+np.searchsorted(sn,pos,'right'))/(2*len(neg)),1-(np.searchsorted(sp,neg,'left')+np.searchsorted(sp,neg,'right'))/(2*len(pos)))
    base_ip,base_in=influence(base)
    extra_details={prefix+'tail_count_'+str(w) for w in [5,10,20]} if number==51 else set()
    assert set(s['details'])==({prefix+'champion'}|{prefix+t for t,_,_ in recipes}|({prefix+'family_half',prefix+'nonnegative_half'} if number==42 else set())|extra_details)
    if number==51:
        for weight in [.05,.10,.20]:
            key=prefix+'tail_count_'+str(int(weight*100))
            for suffix in ['_oof','_test']:
                predicted=((1-weight)*z[prefix+'champion'+suffix]+weight*stores[48]['r48_tail_countmatched'+suffix]).astype('float32')
                assert np.array_equal(predicted,z[key+suffix])
        for kind in ['control','tail']:
            a,b=[stores[48][f'r48_{kind}_{policy}_oof'] for policy in ['matched','countmatched']]
            actual=s['native_count_policy_comparison'][kind]
            assert abs(actual['matched_auc']-roc_auc_score(y,a))<1e-12 and abs(actual['countmatched_auc']-roc_auc_score(y,b))<1e-12
            assert abs(actual['gain']-(roc_auc_score(y,b)-roc_auc_score(y,a)))<1e-12
            assert np.allclose(actual['fold_deltas'],[roc_auc_score(y[fold==f],b[fold==f])-roc_auc_score(y[fold==f],a[fold==f]) for f in range(5)],atol=1e-12,rtol=0)
    secondary_passed=True
    if number in (47,50,51,59):
        from sklearn.model_selection import StratifiedKFold
        expected=np.empty(len(y),dtype='int8')
        for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261104).split(np.zeros(len(y)),y)):expected[va]=f
        assert np.array_equal(expected,z['secondary_fold'])
        pa,pb=z[prefix+'secondary_baseline_oof'],z[prefix+'secondary_expanded_oof']
        gain=float(roc_auc_score(y,pb)-roc_auc_score(y,pa));fd=[float(roc_auc_score(y[expected==f],pb[expected==f])-roc_auc_score(y[expected==f],pa[expected==f])) for f in range(5)]
        sec=s['secondary_meta_validation'];assert abs(gain-sec['gain'])<1e-12 and np.allclose(fd,sec['fold_deltas'],atol=1e-12,rtol=0)
        secondary_passed=gain>0 and sum(v>0 for v in fd)>=4
        assert sec['passed']==secondary_passed and len(s['names'])=={47:32,50:33,51:35,59:30+len(spec["retained_models"])-8}[number]
        if number in (50,51):
            parent_number=47 if number==50 else 50
            control=stores[parent_number][f'r{parent_number}_rank_mild_oof'];candidate=z[prefix+'rank_mild_oof']
            gain=float(roc_auc_score(y,candidate)-roc_auc_score(y,control));wins=sum(roc_auc_score(y[fold==f],candidate[fold==f])>roc_auc_score(y[fold==f],control[fold==f]) for f in range(5))
            check=s['incremental_family_validation'];assert abs(check['gain']-gain)<1e-12 and check['fold_wins']==wins
            secondary_passed=secondary_passed and gain>0 and wins>=4
    for key in s['details']:
        for suffix,n in [('_oof',699960),('_test',299984)]:
            v=z[key+suffix];assert v.shape==(n,) and np.isfinite(v).all() and np.all((v>=0)&(v<=1))
        auc=float(roc_auc_score(y,z[key+'_oof']));fa=[float(roc_auc_score(y[fold==f],z[key+'_oof'][fold==f])) for f in range(5)];deltas=[float(a-b) for a,b in zip(fa,base_fold)]
        assert metrics.loc[key,'status']=='complete' and abs(auc-metrics.loc[key,'oof_auc'])<1e-12 and np.allclose(fa,json.loads(metrics.loc[key,'fold_auc']),atol=1e-12,rtol=0) and np.allclose(deltas,s['details'][key]['fold_deltas'],atol=1e-12,rtol=0)
        if key!=prefix+'champion' and not key.startswith(prefix+'secondary_'):
            ip,inn=influence(z[key+'_oof']);dp,dn=ip-base_ip,inn-base_in;se=float(np.sqrt(dp.var(ddof=1)/len(dp)+dn.var(ddof=1)/len(dn)))
            points.append(dict(model=key,oof_auc=auc,gain=auc-base_auc,fold_deltas=deltas,fold_wins=int(sum(v>0 for v in deltas)),conditional_paired_95ci=[auc-base_auc-1.96*se,auc-base_auc+1.96*se]))
    eligible=sorted([p for p in points if p['gain']>=.00005 and p['fold_wins']>=4 and (secondary_passed or number==51 and p['model'] in extra_details)],key=lambda p:p['oof_auc'],reverse=True);selected=[];hashes=set()
    for p in eligible:
        h=hashlib.sha256(z[p['model']+'_test'].tobytes()).hexdigest()
        if h not in hashes:selected.append(p);hashes.add(h)
        if len(selected)==2:break
    if prepare:
        assert 'new_submission_review' not in s and not (d/'submissions.json').exists();candidates=[]
        for p in selected:
            filename='submission_'+p['model']+'.csv';pd.DataFrame(dict(id=z['test_id'],is_fraud=z[p['model']+'_test'])).to_csv(d/filename,index=False,float_format='%.10f')
            description=('E53 all30 accepted streams plus GPT2 seed2026 and TabPFN100k; primary5fold42 and secondary meta20261104; global OOF research, not fully nested. New predictions goodpjw2008 and Sadam Torres CC0; GPT2 method Chris Deotte/Matapanino. Original credits retained.' if number in (47,50,51,59) else 'E48/E49 all22 accepted streams plus8 raw predictors; research5fold42, not fully nested. Megayak/Alex Apache2; MathsOnChain CC BY4; TabPack CC0; GPT2 Masaya Kawamata/Chris Deotte CC BY4.')
            if number==59:description='E63 fixed round42 stack plus DavutKursun public paired foundation-model outputs, TabICL and Prior Labs. Seed42 and secondary meta research CV. Original model credits retained.'
            if number==50:description='E55 categorical tree-augmented likelihood view plus all32 retained streams; primary5fold42, positive incremental gain versus32 and secondary meta20261104. Global public OOF research, not fully nested. Original bank, GPT2 and TabPFN credits retained; new TAN trained on outer-excluded rows.'
            if number==51:description='E54 count-matched inference; '+p['model']+'; fixed35-stream C1 or predeclared cumulative-tail probability addition to accepted42. Fivefold42 research; global public OOF is not fully nested. All source credits retained. Actual secondary outer confirmation required before upload.'
            candidates.append(dict(model=p['model'],filename=filename,oof_auc=p['oof_auc'],research_only=True,sha256=hashlib.sha256((d/filename).read_bytes()).hexdigest(),description=description))
        s['new_submission_review']=dict(authorization='User requested continuing the revised experiment plan through qualifying submissions',research_meta_cv_only=True,locked_before_public_scoring_at=datetime.now(timezone.utc).isoformat(),minimum_gain=.00005,minimum_fold_wins=4,maximum_submissions=2,candidates=candidates,points=points)
        if number==50:s['new_submission_review'].update(maximum_submissions=1,requires_secondary_outer_validation=bool(candidates),secondary_outer_validation_passed=False)
        if number==51:s['new_submission_review'].update(requires_secondary_outer_validation=bool(candidates),secondary_outer_validation_passed=False)
        s['candidates']=candidates;(d/'candidates.json').write_text(json.dumps(candidates,indent=2))
    if 'new_submission_review' in s:
        review=s['new_submission_review'];assert [p['model'] for p in selected]==[p['model'] for p in review['candidates']]
        for p in review['candidates']:
            path=d/p['filename'];assert hashlib.sha256(path.read_bytes()).hexdigest()==p['sha256'];csv=pd.read_csv(path)
            assert list(csv)==['id','is_fraud'] and np.array_equal(csv.id,z['test_id']) and csv.id.is_unique and csv.is_fraud.between(0,1).all() and np.isfinite(csv.is_fraud).all() and np.max(abs(csv.is_fraud.to_numpy()-z[p['model']+'_test']))<=5.01e-11
    report=dict(verified_at=datetime.now(timezone.utc).isoformat(),code_sha256=code,max_prediction_error=maximum,max_fit_kkt=kkt_max,coefficient_diagnostics=fit_diagnostics,points=points,
        uncertainty_note='Paired conditional fixed-score AUC intervals exclude training variation, model selection and public-source bias; not an untouched significance test.')
    s['multisource_audit']=report;(d/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(report));return report


def audit_expansion_artifacts(prepare=False):
    """Independent local prediction arithmetic only; no model fitting."""
    import os,sys,json,hashlib,io
    from pathlib import Path
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    d=Path('artifacts/round37');s=json.loads((d/'summary.json').read_text());r=json.loads((d/'remote.json').read_text())
    source_hash=hashlib.sha256(r['pipelineSource'].replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert s['status']=='complete' and s['code_sha256']==r['pipeline_sha256']==source_hash
    spec=json.loads((d/'input_sources.json').read_text());assert spec==s['expansion_sources']
    proof=json.loads((d/'input_audit.json').read_text());assert hashlib.sha256((d/'external_inputs.npz').read_bytes()).hexdigest()==proof['archive_sha256']
    z=np.load(d/'predictions.npz',allow_pickle=False);ext=np.load(d/'external_inputs.npz',allow_pickle=False)
    stores={n:np.load(f'artifacts/round{n}/predictions.npz',allow_pickle=False) for n in [10,11,12,14,20,22]}
    for key in ['target','fold','train_id','test_id']:
        assert np.array_equal(z[key],ext[key])
        for store in stores.values():assert np.array_equal(z[key],store[key])
    y,fold=z['target'],z['fold'];assert hashlib.sha256(fold.tobytes()).hexdigest()==s['fold_sha256']
    sources=[(12,'r12_elastic_verified'),(20,'r20_teacher_elastic'),(20,'r20_residual_control'),(20,'r20_distilled'),(10,'r10_glm_boost'),(11,'r11_e13_xgb_margin'),(14,'r14_realmlp')]
    others=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
    points=[];max_error=0.;max_gradient=0.;base_auc=float(roc_auc_score(y,z['r37_champion_oof']));assert abs(base_auc-.951774631202291)<1e-12
    base_folds=[roc_auc_score(y[fold==f],z['r37_champion_oof'][fold==f]) for f in range(5)]
    ranklog=lambda a:logit(np.clip(rankdata(a,method='average')/(len(a)+1),1e-6,1-1e-6))
    matrices={}
    for suffix in ['_oof','_test']:
        cols=[stores[n][name+suffix] for n,name in sources]
        public=np.load('data/public_gpt2/'+('oof' if suffix=='_oof' else 'test')+'.npy',allow_pickle=False)
        cols+=[expit(public)]+[stores[22]['external_'+n+suffix] for n in others]
        for name in spec['models']:
            a=ext['bank_'+name+suffix];assert np.array_equal(z['input_bank_'+name+suffix],a);cols.append(a)
        assert np.array_equal(z['r37_champion'+suffix],stores[22]['r22_rank_expanded_mild'+suffix])
        assert np.array_equal(z['input_lm7'+suffix],ext['lm7'+suffix])
        matrices[suffix]=np.column_stack([ranklog(a) for a in cols])
    for name,detail in s['details'].items():
        if name=='r37_champion':continue
        view=name.split('_')[1];c=detail['config'];assert c['C']==(.01 if name.endswith('strong') else 1.) and len(c['fold_models'])==5
        for suffix in ['_oof','_test']:
            a=matrices[suffix]
            if view!='bank':
                extra=ranklog(ext['lm7'+suffix])
                if view=='seedmean':extra=.5*extra+.5*a[:,12]
                a=np.column_stack([a,extra])
            assert a.shape[1]==len(c['inputs'])
            if suffix=='_oof':
                for f,m in enumerate(c['fold_models']):
                    tr,va=fold!=f,fold==f;assert m['fold']==f and m['fit_rows']==int(tr.sum())==559968
                    mean=a[tr].mean(0);scale=a[tr].std(0);assert np.allclose(mean,m['scaler_mean'],atol=1e-10) and np.allclose(scale,m['scaler_scale'],atol=1e-10)
                    w=np.array(m['coefficients']);intercept=m['intercept'];assert len(w)==a.shape[1]
                    pred=expit(((a[va]-mean)/scale)@w+intercept);max_error=max(max_error,float(np.max(abs(pred-z[name+suffix][va]))))
                    train=(a[tr]-mean)/scale;res=expit(train@w+intercept)-y[tr]
                    gradient=train.T@res/len(res)+w/(c['C']*len(res));max_gradient=max(max_gradient,float(np.max(abs(gradient))),abs(float(res.mean())))
                fit_design=a
            else:
                m=c['full_model'];assert np.allclose(fit_design.mean(0),m['scaler_mean'],atol=1e-10) and np.allclose(fit_design.std(0),m['scaler_scale'],atol=1e-10)
                pred=expit(((a-np.array(m['scaler_mean']))/np.array(m['scaler_scale']))@np.array(m['coefficients'])+m['intercept'])
                max_error=max(max_error,float(np.max(abs(pred-z[name+suffix]))))
        auc=float(roc_auc_score(y,z[name+'_oof']));deltas=[float(roc_auc_score(y[fold==f],z[name+'_oof'][fold==f])-base_folds[f]) for f in range(5)]
        assert np.allclose(deltas,detail['fold_deltas'],atol=1e-12)
        points.append(dict(model=name,oof_auc=auc,gain=auc-base_auc,fold_deltas=deltas,fold_wins=int(sum(v>0 for v in deltas))))
    assert max_error<1e-7 and max_gradient<1e-6,(max_error,max_gradient)
    eligible=[p for p in points if p['gain']>=.00005 and p['fold_wins']>=4]
    selected=[]
    for family in ['bank','LM']:
        choices=[p for p in eligible if (p['model'].startswith('r37_bank_'))==(family=='bank')]
        if choices:selected.append(max(choices,key=lambda p:p['oof_auc']))
    if prepare:
        assert 'new_submission_review' not in s and not (d/'submissions.json').exists()
        candidates=[]
        for p in selected:
            filename='submission_'+p['model']+'.csv'
            pd.DataFrame(dict(id=z['test_id'],is_fraud=z[p['model']+'_test'])).to_csv(d/filename,index=False,float_format='%.10f')
            candidates.append(dict(model=p['model'],filename=filename,oof_auc=p['oof_auc'],research_only=True,sha256=hashlib.sha256((d/filename).read_bytes()).hexdigest(),description='E44/E45 expanded public CC0 bank plus LM7; '+p['model']+'; research5fold42 OOF '+str(p['oof_auc'])+'; not fully nested; cumulative original13 streams retained; GPT2 Masaya Kawamata/Chris Deotte CC BY4'))
        import datetime
        s['new_submission_review']=dict(authorization='User requested proceeding with experiment plan and submissions',locked_before_public_scoring_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),minimum_gain=.00005,minimum_fold_wins=4,selection_policy='Best qualifying bank-only and best qualifying LM-inclusive; chosen before public scoring, not preregistered before CV',research_meta_cv_only=True,points=points,candidates=candidates)
        s['candidates']=candidates;(d/'candidates.json').write_text(json.dumps(candidates,indent=2))
    review=s.get('new_submission_review');assert review and [v['model'] for v in review['candidates']]==[v['model'] for v in selected]
    for c in review['candidates']:
        file=d/c['filename'];assert hashlib.sha256(file.read_bytes()).hexdigest()==c['sha256']
        a=pd.read_csv(file);assert list(a)==['id','is_fraud'] and len(a)==299984 and a.id.is_unique and np.array_equal(a.id,z['test_id']) and np.isfinite(a.is_fraud).all() and a.is_fraud.between(0,1).all()
        assert np.max(abs(a.is_fraud-z[c['model']+'_test']))<5.01e-11
    s['expansion_audit']=dict(frozen_inputs_and_source_verified=True,max_prediction_error=max_error,max_fit_gradient=max_gradient,all_scalers_training_only=True,points=points)
    (d/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(dict(audit=s['expansion_audit'],candidates=review['candidates'])))


def run_secondary_meta_validation():
    """Fixed second meta split for the selected bank; no new test predictions."""
    import json,hashlib,signal,time
    from pathlib import Path
    import numpy as np,pandas as pd
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Secondary meta budget')));signal.alarm(1800)
    began=time.monotonic();out=Path('/kaggle/working');root=Path('/kaggle/input');needed={10,11,12,14,20,22,37,42};stores={};info={};sources={}
    for path in root.rglob('predictions.npz'):
        sp=path.with_name('summary.json')
        if not sp.exists():continue
        s=json.loads(sp.read_text());n=s.get('round')
        if n not in needed:continue
        assert n not in stores and s['status']=='complete' and s['split_seed']==42
        stores[n]=np.load(path,allow_pickle=False);info[n]=s;sources[str(n)]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),code_sha256=s['code_sha256'])
    assert set(stores)==needed
    z=stores[42];y,fold=z['target'],z['fold'];arrays={k:z[k] for k in ['train_id','test_id','target','fold']}
    for a in stores.values():
        for k in arrays:assert np.array_equal(a[k],arrays[k])
    cols=[stores[n][k+'_oof'] for n,k in [(12,'r12_elastic_verified'),(20,'r20_teacher_elastic'),(20,'r20_residual_control'),(20,'r20_distilled'),(10,'r10_glm_boost'),(11,'r11_e13_xgb_margin'),(14,'r14_realmlp')]]
    public=[p for p in root.rglob('oof.npy') if hashlib.sha256(p.read_bytes()).hexdigest()==info[42]['public_hashes']['oof']];assert public
    cols += [expit(np.load(sorted(public)[0],allow_pickle=False))]
    cols += [stores[22]['external_'+k+'_oof'] for k in ['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']]
    cols += [stores[37]['input_bank_'+k+'_oof'] for k in info[37]['expansion_sources']['models']]
    ranklog=lambda a:logit(np.clip(rankdata(a,method='average')/(len(a)+1),1e-6,1-1e-6))
    X=np.column_stack([ranklog(a) for a in cols]);lm=.5*X[:,12]+.5*ranklog(stores[37]['input_lm7_oof'])
    X=np.column_stack([X,lm]+[ranklog(z['input_'+k+'_oof']) for k in info[42]['expansion_sources']['retained_models']]);assert X.shape[1]==30
    meta=np.empty(len(y),dtype='int8');splits=list(StratifiedKFold(5,shuffle=True,random_state=20261104).split(np.zeros(len(y)),y))
    for f,(_,va) in enumerate(splits):meta[va]=f
    arrays['meta_fold']=meta;details={};records=[]
    for name,width in [('baseline22',22),('expanded30',30)]:
        pred=np.full(len(y),np.nan);models=[]
        for f,(tr,va) in enumerate(splits):
            scaler=StandardScaler().fit(X[tr,:width]);m=LogisticRegression(C=1.,solver='newton-cholesky',tol=1e-9,max_iter=300).fit(scaler.transform(X[tr,:width]),y[tr]);assert m.n_iter_[0]<300
            pred[va]=m.predict_proba(scaler.transform(X[va,:width]))[:,1]
            models.append(dict(fold=f,fit_rows=len(tr),coefficients=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
        key='r45_'+name;arrays[key+'_oof']=pred.astype('float32');auc=float(roc_auc_score(y,arrays[key+'_oof']));fa=[float(roc_auc_score(y[va],arrays[key+'_oof'][va])) for _,va in splits]
        details[key]=dict(width=width,C=1.,fold_models=models,oof_auc=auc,fold_auc=fa);records.append(dict(run_id=key,status='complete',oof_auc=auc,fold_auc=json.dumps(fa)))
    a,b=details['r45_baseline22'],details['r45_expanded30'];deltas=[v-u for u,v in zip(a['fold_auc'],b['fold_auc'])]
    result=dict(round=45,status='complete',folds=5,split_seed=42,meta_split_seed=20261104,sources=sources,details=details,gain=b['oof_auc']-a['oof_auc'],fold_deltas=deltas,fold_wins=int(sum(v>0 for v in deltas)),
        code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),seconds=time.monotonic()-began,
        limitation='Secondary meta-split stability on the SAME global base OOF; correlated with primary CV, not untouched or fully nested. Same fixed C1 recipe, no retuning or new test file.')
    np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False);(out/'summary.json').write_text(json.dumps(result,indent=2));(out/'candidates.json').write_text('[]')
    print('SECONDARY_META_COMPLETE',json.dumps(dict(gain=result['gain'],fold_deltas=deltas,fold_wins=result['fold_wins'])),flush=True)


def audit_numeric_token_partitions():
    """Label-free E50 screen against the exact existing cents-key partition."""
    import hashlib,json,signal,time
    from pathlib import Path
    import numpy as np,pandas as pd
    from transformers import GPT2TokenizerFast
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Token partition audit budget')));signal.alarm(1800)
    began=time.monotonic();out=Path('/kaggle/working');root=Path('/kaggle/input')
    train=next(p for p in root.rglob('train.csv') if 'playground-series-s6e11' in str(p));test=train.with_name('test.csv')
    fields=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
    frame=pd.concat([pd.read_csv(p,usecols=fields,dtype=str,keep_default_na=False) for p in [train,test]],ignore_index=True)
    revision='607a30d783dfa663caf39e06633721c8d4cfcd7e';tok=GPT2TokenizerFast.from_pretrained('openai-community/gpt2',revision=revision)
    records=[]
    for c in fields:
        values=pd.unique(frame[c]);encoded=tok([' '+v for v in values],add_special_tokens=False)['input_ids']
        assert all(len(v)>0 for v in encoded)
        # Match FeatureRecipe: inputs are first float32, then promoted to float64 for rounding.
        units=np.rint(values.astype('float32').astype('float64')*100).astype('int64');cents=units%100
        for n in [1,2]:
            keys=['_'.join(map(str,v[-n:])) for v in encoded];table=pd.DataFrame(dict(new=keys,old=cents))
            new_to_old=int(table.groupby('new',sort=False).old.nunique().max());old_to_new=int(table.groupby('old',sort=False).new.nunique().max())
            records.append(dict(field=c,tail_tokens=n,unique_spellings=len(values),new_groups=int(table.new.nunique()),old_groups=int(table.old.nunique()),
                maximum_old_groups_per_new_key=new_to_old,maximum_new_groups_per_old_key=old_to_new,identical_partition=new_to_old==old_to_new==1,
                mapping_sha256=hashlib.sha256(pd.util.hash_pandas_object(table,index=False).to_numpy().tobytes()).hexdigest()))
        print('TOKEN_PARTITION_AUDIT',c,json.dumps(records[-2:]),flush=True)
    result=dict(round=43,status='complete',folds=0,kind='label_free_feature_partition_audit',rows=len(frame),tokenizer_revision=revision,records=records,
        all_redundant=all(r['identical_partition'] for r in records),labels_read=False,model_fitted=False,seconds=time.monotonic()-began,
        fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [train,test]},code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest())
    (out/'summary.json').write_text(json.dumps(result,indent=2));(out/'candidates.json').write_text('[]')
    np.savez_compressed(out/'predictions.npz',partition_counts=np.array([[r['new_groups'],r['old_groups'],r['maximum_old_groups_per_new_key'],r['maximum_new_groups_per_old_key']] for r in records],dtype='int64'))
    pd.DataFrame(records).to_csv(out/'experiments.csv',index=False);print('TOKEN_PARTITION_AUDIT_COMPLETE',result['all_redundant'],flush=True)


def run_inference_policy_diagnostic():
    """E32: score internal fold-model features before versus after averaging."""
    import json,hashlib,signal,time
    from pathlib import Path
    import numpy as np
    from scipy.special import expit,logit
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Inference diagnostic budget')));signal.alarm(1800)
    began=time.monotonic();out=Path('/kaggle/working');stores={};sources={}
    for p in Path('/kaggle/input').rglob('predictions.npz'):
        info=p.with_name('summary.json')
        if not info.exists():continue
        s=json.loads(info.read_text());n=s.get('round')
        if n not in [12,20]:continue
        assert n not in stores and s['status']=='complete' and s['split_seed']==42 and s['folds']==5
        stores[n]=np.load(p,allow_pickle=False);sources[str(n)]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),code_sha256=s['code_sha256'])
    assert set(stores)=={12,20}
    ref=stores[20];arrays={k:ref[k] for k in ['train_id','test_id','target','fold']};y,fold=arrays['target'],arrays['fold']
    for a in stores.values():
        for k in arrays:assert np.array_equal(arrays[k],a[k])
    members=[(12,'r12_elastic_verified'),(20,'r20_residual_control'),(20,'r20_distilled')]
    ranklog=lambda a:logit(np.clip(rankdata(a,method='average')/(len(a)+1),1e-6,1-1e-6))
    zo=np.column_stack([ranklog(stores[n][k+'_oof']) for n,k in members]);mean_columns=[];fold_columns=[]
    for f in range(5):fold_columns.append(np.column_stack([stores[n][f'{k}_foldtest_f{f}'] for n,k in members]))
    # Reconstruct the input averaging directly from saved per-fold vectors.
    for j,(n,k) in enumerate(members):
        a=np.mean([m[:,j] for m in fold_columns],axis=0).astype('float32')
        assert np.array_equal(a,stores[n][k+'_test'])
        mean_columns.append(ranklog(a))
    zt=np.column_stack(mean_columns);pred=np.full(len(y),np.nan);fits=[]
    def fit(a,labels):
        scaler=StandardScaler().fit(a);m=LogisticRegression(C=1.,solver='newton-cholesky',tol=1e-9,max_iter=300).fit(scaler.transform(a),labels)
        assert m.n_iter_[0]<300
        return scaler,m,dict(coefficients=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())
    for f in range(5):
        tr,va=fold!=f,fold==f;scaler,m,metadata=fit(zo[tr],y[tr]);pred[va]=m.predict_proba(scaler.transform(zo[va]))[:,1]
        fits.append(dict(fold=f,fit_rows=int(tr.sum()),**metadata))
    scaler,m,metadata=fit(zo,y);arrays['r41_stack_oof']=pred.astype('float32')
    arrays['r41_average_then_score_test']=m.predict_proba(scaler.transform(zt))[:,1].astype('float32')
    per=[];correlations=[]
    for f,a in enumerate(fold_columns):
        z=np.column_stack([ranklog(a[:,j]) for j in range(3)]);v=m.predict_proba(scaler.transform(z))[:,1]
        arrays[f'r41_score_then_average_foldtest_f{f}']=v.astype('float32');per.append(v)
        correlations.append(np.corrcoef(z,rowvar=False).tolist())
    arrays['r41_score_then_average_test']=np.mean(per,axis=0).astype('float32')
    a,b=arrays['r41_average_then_score_test'],arrays['r41_score_then_average_test']
    for v in [arrays['r41_stack_oof'],a,b]:assert np.isfinite(v).all() and np.all((v>=0)&(v<=1))
    result=dict(round=41,status='complete',folds=5,split_seed=42,sources=sources,members=members,C=1.,fold_models=fits,full_model=metadata,
        oof_auc=float(roc_auc_score(y,arrays['r41_stack_oof'])),fold_auc=[float(roc_auc_score(y[fold==f],arrays['r41_stack_oof'][fold==f])) for f in range(5)],
        policy_difference=dict(mean_absolute_probability=float(np.mean(abs(a-b))),maximum_absolute_probability=float(np.max(abs(a-b))),rank_correlation=float(np.corrcoef(rankdata(a),rankdata(b))[0,1])),
        correlation_oof=np.corrcoef(zo,rowvar=False).tolist(),correlation_mean_test=np.corrcoef(zt,rowvar=False).tolist(),correlation_fold_test=correlations,
        code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),seconds=time.monotonic()-began,
        limitation='Global saved OOF meta CV is research, not fully nested. Both test operations share one OOF reference; the test-only operation difference has no measured AUC gain. Diagnostic only, no candidate or submission.')
    np.savez_compressed(out/'predictions.npz',**arrays);(out/'summary.json').write_text(json.dumps(result,indent=2));(out/'candidates.json').write_text('[]')
    import pandas as pd
    pd.DataFrame([dict(run_id='r41_stack',status='complete',oof_auc=result['oof_auc'],fold_auc=json.dumps(result['fold_auc']))]).to_csv(out/'experiments.csv',index=False)
    print('INFERENCE_POLICY_DIAGNOSTIC_COMPLETE',json.dumps(result['policy_difference']),flush=True)


def audit_categorical_tan(probe_only=False):
    """Replay E55 sufficient statistics and scoring, without relearning its tree."""
    import os,sys,ast,json,hashlib
    from pathlib import Path
    from datetime import datetime,timezone
    sys.path.insert(0,str(Path(os.environ['TEMP'])/'fraud-python-syntax'/'numerical-packages'))
    import numpy as np,pandas as pd
    from scipy.special import expit,logit
    from sklearn.model_selection import StratifiedKFold,train_test_split
    from sklearn.metrics import roc_auc_score
    root=Path('artifacts/round49');out=root/'preflight' if probe_only else root
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'));r=json.loads((out/'remote.json').read_text(encoding='utf-8'))
    source=r['pipelineSource'];digest=lambda text:hashlib.sha256(text.replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest()
    assert s['round']==49 and s['status']==('smoke_complete' if probe_only else 'complete') and s['folds']==(0 if probe_only else 5) and s['split_seed']==42
    assert digest(source)==s['code_sha256']==r['pipeline_sha256']
    p=json.loads((root/'preflight/summary.json').read_text(encoding='utf-8'));q=p['resource_probe'];m=p['progress']['0']
    seconds=300+1.5*5*(m['fit_seconds']*559968/90000+m['query_seconds']*439976/10000);host=q['baseline_rss']+1.3*max(0,q['peak_rss']-q['baseline_rss'])*559968/90000
    assert abs(seconds-q['full_seconds_projection'])<1e-6 and abs(host-q['host_projection'])<1 and q['fit_rows']==90000 and q['query_rows']==10000 and q['no_auc_selection']
    passed=seconds<=3600 and host<=.8*q['host_limit'];assert passed==q['gate_passed']
    if not probe_only:assert passed and r['tan_probe_acceptance']['code_sha256']==s['code_sha256']==p['code_sha256']
    assert s['config']==p['config'] and s['config']['nodes']==30 and s['config']['smoothing']==50 and s['config']['numeric_bins']==16
    for fn,h in s['fingerprints'].items():assert hashlib.sha256(Path('data',fn).read_bytes()).hexdigest()==h
    funcs=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in ['categorical_tan_features','predict_categorical_tan']];ns={};exec(compile(ast.Module(body=funcs,type_ignores=[]),'frozen_tan_inference','exec'),ns)
    train=pd.read_csv('data/train.csv',float_precision='round_trip');test=pd.read_csv('data/test.csv',float_precision='round_trip');y=train.is_fraud.to_numpy(dtype='int8');maximum=0.
    with np.load(out/'predictions.npz') as z:
        assert np.array_equal(z['train_id'],train.id) and np.array_equal(z['test_id'],test.id) and np.array_equal(z['target'],y)
        splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y));priors=[]
        for f,(outer,va) in enumerate(splits[:1] if probe_only else splits):
            assert np.all(z['fold'][va]==f);tr=train_test_split(outer,train_size=90000,stratify=y[outer],random_state=20261117)[0] if probe_only else outer
            m=s['progress'][str(f)];state=m['preprocessing'];cards=state['cardinalities'];parents=z[f'r49_parents_f{f}'];weights=z[f'r49_structure_f{f}']
            assert m['fit_rows']==state['fit_rows']==len(tr) and m['class_counts']==np.bincount(y[tr],minlength=2).tolist() and abs(m['prior']-y[tr].mean())<1e-15
            assert m['training_index_sha256']==hashlib.sha256(tr.astype('int64').tobytes()).hexdigest() and m['device']=='cpu'
            assert weights.shape==(30,30) and np.isfinite(weights).all() and np.allclose(weights,weights.T,atol=1e-14,rtol=0) and np.all(weights>=0)
            selected={0};expected=np.full(30,-1,dtype='int32')
            while len(selected)<30:
                _,a,b=max((weights[i,j],-i,-j) for i in sorted(selected) for j in range(30) if j not in selected);a,b=-a,-b;expected[b]=a;selected.add(b)
            assert np.array_equal(parents,expected)
            fit=train.iloc[tr]
            for c,vocab in state['vocabularies'].items():assert sorted(fit[c].astype(str).unique().tolist())==vocab
            for c,edges in state['edges'].items():assert np.array_equal(np.unique(np.quantile(fit[c].to_numpy(dtype='float64'),np.arange(1,16)/16)),edges)
            nodes,_=ns['categorical_tan_features'](fit,state);tables=[z[f'r49_log_table_f{f}_node{j}'] for j in range(30)]
            for c in (0,1):
                a=nodes[y[tr]==c];marginals=[(np.bincount(a[:,j],minlength=k)+50./k)/(len(a)+50.) for j,k in enumerate(cards)]
                for j,k in enumerate(cards):
                    if parents[j]<0:prob=marginals[j][None,:]
                    else:
                        parent=int(parents[j]);counts=np.bincount(a[:,parent]*k+a[:,j],minlength=cards[parent]*k).reshape(cards[parent],k)
                        prob=(counts+50*marginals[j][None,:])/(counts.sum(1)[:,None]+50.)
                    assert np.allclose(tables[j][c],np.log(prob),atol=1e-13,rtol=0) and np.allclose(np.exp(tables[j][c]).sum(1),1.,atol=1e-12,rtol=0)
            model=dict(parents=parents,log_tables=tables);priors.append(m['prior'])
            for label,frame in [('foldval',train.iloc[va[:5000] if probe_only else va]),('foldtest',test.iloc[:5000] if probe_only else test)]:
                for offset in range(0,len(frame),10000):
                    n,_=ns['categorical_tan_features'](frame.iloc[offset:offset+10000],state);llr=ns['predict_categorical_tan'](n,model);actual=z[f'r49_tan_margin_{label}_f{f}'][offset:offset+len(n)]
                    assert np.max(abs(llr-actual))<1e-11
                    maximum=max(maximum,float(np.max(abs(expit(llr+logit(m['prior']))-z[f'r49_tan_{label}_f{f}'][offset:offset+len(n)]))))
            del nodes,fit
        if not probe_only:
            for f,(_,va) in enumerate(splits):assert np.array_equal(z['r49_tan_oof'][va],z[f'r49_tan_foldval_f{f}']) and np.array_equal(z['r49_tan_margin_oof'][va],z[f'r49_tan_margin_foldval_f{f}'])
            test_llr=np.mean([z[f'r49_tan_margin_foldtest_f{f}'] for f in range(5)],axis=0);assert np.array_equal(test_llr,z['r49_tan_margin_test']) and np.array_equal(expit(test_llr+np.mean(logit(np.array(priors)))).astype('float32'),z['r49_tan_test'])
            record=pd.read_csv(out/'experiments.csv').iloc[0];assert abs(roc_auc_score(y,z['r49_tan_oof'])-record.oof_auc)<1e-12
            assert np.allclose([roc_auc_score(y[va],z['r49_tan_oof'][va]) for _,va in splits],json.loads(record.fold_auc),atol=1e-12,rtol=0)
    assert maximum<1e-7
    report=dict(verified_at=datetime.now(timezone.utc).isoformat(),code_sha256=s['code_sha256'],resource_gate_passed=passed,full_seconds_projection=seconds,maximum_probability_reconstruction_error=maximum,fit_partition_preprocessing_and_selected_edge_counts_verified=True,fold_outputs_replayed=True,limitation='The full pairwise CMI matrix was not independently recalculated; its stored maximum spanning tree, selected-edge counts, smoothing and all prediction operations were verified.');s['tan_audit']=report;(out/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(report));return report


def categorical_tan_features(frame, state=None):
    """Thirty E55 nodes; vocabularies/quantiles learned on actual fitting rows."""
    import numpy as np
    categorical=['merchant_category','card_type','auth_method','channel','device_type','is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
    numeric=['amount_usd','hours_since_last_txn','txn_count_last_24h','distance_from_home_km','card_age_months','customer_age','account_balance_usd','cvv_retry_count','velocity_score','time_of_day_hour','day_of_week','merchant_risk_score','prior_disputes']
    decimal=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
    fitting=state is None
    if fitting:state=dict(vocabularies={},edges={},fit_rows=len(frame),names=categorical+numeric+['cents_'+c for c in decimal])
    arrays,cards=[],[]
    for c in categorical:
        text=frame[c].astype(str)
        if fitting:state['vocabularies'][c]=sorted(text.unique().tolist())
        vocab=state['vocabularies'][c];codes=text.map({v:i for i,v in enumerate(vocab)}).fillna(len(vocab)).to_numpy(dtype='int32')
        arrays.append(codes);cards.append(len(vocab)+1)
    for c in numeric:
        values=frame[c].to_numpy(dtype='float64');assert np.isfinite(values).all()
        if fitting:state['edges'][c]=np.unique(np.quantile(values,np.arange(1,16)/16)).tolist()
        edges=np.array(state['edges'][c]);arrays.append(np.searchsorted(edges,values,side='right').astype('int32'));cards.append(len(edges)+2)
    for c in decimal:
        values=frame[c].to_numpy(dtype='float64');assert np.isfinite(values).all()
        arrays.append((np.rint(100*values).astype('int64')%100).astype('int32'));cards.append(101)
    result=np.column_stack(arrays);assert result.shape==(len(frame),30) and max(cards)<=101
    if fitting:state['cardinalities']=cards
    else:assert cards==state['cardinalities']
    return result,state


def fit_categorical_tan(nodes, labels, cards):
    """Fixed50-mass conditional backoff; CMI tree from training labels only."""
    import numpy as np
    labels=np.asarray(labels);assert set(np.unique(labels))=={0,1}
    assert nodes.shape==(len(labels),len(cards)) and len(cards)<=30
    for j,k in enumerate(cards):assert np.all((nodes[:,j]>=0)&(nodes[:,j]<k))
    n,d=nodes.shape;classes=[nodes[labels==c] for c in (0,1)]
    counts=np.bincount(labels,minlength=2);prior=counts/n;weights=np.zeros((d,d))
    for i in range(d):
        for j in range(i):
            value=0.
            for c,a in enumerate(classes):
                table=np.bincount(a[:,i]*cards[j]+a[:,j],minlength=cards[i]*cards[j]).reshape(cards[i],cards[j]).astype('float64')
                rr,cc=np.nonzero(table);v=table[rr,cc]
                value+=prior[c]*np.sum(v/len(a)*np.log(v*len(a)/(table.sum(1)[rr]*table.sum(0)[cc])))
            weights[i,j]=weights[j,i]=max(float(value),0.)
    parents=np.full(d,-1,dtype='int32');chosen={0}
    while len(chosen)<d:
        _,parent,child=max((weights[i,j],-i,-j) for i in sorted(chosen) for j in range(d) if j not in chosen)
        parent,child=-parent,-child;parents[child]=parent;chosen.add(child)
    marginals=[[(np.bincount(a[:,j],minlength=k)+50./k)/(len(a)+50.) for j,k in enumerate(cards)] for a in classes]
    tables=[]
    for j,k in enumerate(cards):
        conditional=[]
        for c,a in enumerate(classes):
            if parents[j]<0:p=marginals[c][j][None,:]
            else:
                parent=int(parents[j]);table=np.bincount(a[:,parent]*k+a[:,j],minlength=cards[parent]*k).reshape(cards[parent],k).astype('float64')
                p=(table+50*marginals[c][j][None,:])/(table.sum(1)[:,None]+50.)
            assert np.all(p>0) and np.allclose(p.sum(1),1.,atol=1e-12,rtol=0)
            conditional.append(np.log(p))
        tables.append(np.stack(conditional))
    return dict(parents=parents,log_tables=tables,prior=float(prior[1]),fit_rows=n,class_counts=counts.tolist(),smoothing=50.,conditional_mutual_information=weights)


def predict_categorical_tan(nodes, model):
    import numpy as np
    scores=np.zeros((len(nodes),2),dtype='float64')
    for j,parent in enumerate(model['parents']):
        index=np.zeros(len(nodes),dtype='int32') if parent<0 else nodes[:,parent]
        scores+=model['log_tables'][j][:,index,nodes[:,j]].T
    result=scores[:,1]-scores[:,0];assert np.isfinite(result).all()
    return result


def run_categorical_tan():
    """E55 bounded Kaggle CPU probe/CV; no model or public-score search."""
    import json,time,signal,hashlib,resource
    from pathlib import Path
    import numpy as np,pandas as pd,sklearn
    from scipy.special import expit,logit
    from sklearn.model_selection import StratifiedKFold,train_test_split
    from sklearn.metrics import roc_auc_score
    out=Path('/kaggle/working');assert out.exists(),'Full E55 execution belongs on Kaggle'
    smoke=os.environ.get('FRAUD_SMOKE')=='1';began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('E55 CPU budget')));signal.alarm(1800 if smoke else 3300)
    comp=next(p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'sample_submission.csv').exists())
    train=pd.read_csv(comp/'train.csv',dtype=str);test=pd.read_csv(comp/'test.csv',dtype=str)
    y=train.is_fraud.to_numpy(dtype='float64').astype('int8');ids=train.id.to_numpy(dtype='int64');tid=test.id.to_numpy(dtype='int64')
    assert len(y)==699960 and int(y.sum())==11689 and np.array_equal(ids,np.arange(699960)) and np.array_equal(tid,np.arange(699960,999944))
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y));fold=np.empty(len(y),dtype='int8')
    for f,(_,va) in enumerate(folds):fold[va]=f
    assert hashlib.sha256(fold.tobytes()).hexdigest()=='6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04'
    arrays=dict(train_id=ids,test_id=tid,target=y,fold=fold);records=[]
    summary=dict(round=49,status='partial',folds=0 if smoke else 5,split_seed=42,execution='Kaggle CPU two threads',feature_release='E55 complementary30-node view; existing cumulative bank retained for incremental comparison',config=dict(nodes=30,numeric_bins=16,smoothing=50,root='merchant_category',structure='Maximum spanning tree of training conditional mutual information, empirical class priors',unknown='Explicit reserved bucket; conditional tables back off to class marginals',test_aggregation='Mean five fold log likelihood ratios plus mean log prior odds; stored raw ratios'),fingerprints={k:hashlib.sha256((comp/k).read_bytes()).hexdigest() for k in ['train.csv','test.csv']},code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),progress={},candidates=[])
    def save():
        np.savez_compressed(out/'predictions.tmp.npz',**arrays);(out/'predictions.tmp.npz').replace(out/'predictions.npz')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));pd.DataFrame(records).to_csv(out/'experiments.csv',index=False);(out/'candidates.json').write_text('[]')
    oof=np.full(len(y),np.nan,dtype='float32');margin=np.full(len(y),np.nan,dtype='float64');priors=[]
    for f,(outer,va) in enumerate(folds[:1] if smoke else folds):
        tr=train_test_split(outer,train_size=90000,stratify=y[outer],random_state=20261117)[0] if smoke else outer
        baseline=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024;start=time.monotonic()
        nodes,preprocessing=categorical_tan_features(train.iloc[tr]);model=fit_categorical_tan(nodes,y[tr],preprocessing['cardinalities']);fit_seconds=time.monotonic()-start
        del nodes
        arrays[f'r49_parents_f{f}']=model['parents'];arrays[f'r49_structure_f{f}']=model['conditional_mutual_information']
        for j,t in enumerate(model['log_tables']):arrays[f'r49_log_table_f{f}_node{j}']=t
        start=time.monotonic()
        for label,frame in [('foldval',train.iloc[va[:5000] if smoke else va]),('foldtest',test.iloc[:5000] if smoke else test)]:
            values=[]
            for offset in range(0,len(frame),10000):
                nodes,_=categorical_tan_features(frame.iloc[offset:offset+10000],preprocessing);values.append(predict_categorical_tan(nodes,model))
            llr=np.concatenate(values);prob=expit(llr+logit(model['prior']));assert np.isfinite(prob).all() and np.ptp(prob)>1e-8
            arrays[f'r49_tan_margin_{label}_f{f}']=llr;arrays[f'r49_tan_{label}_f{f}']=prob.astype('float32')
        query_seconds=time.monotonic()-start;priors.append(model['prior'])
        summary['progress'][str(f)]=dict(fit_rows=len(tr),class_counts=model['class_counts'],prior=model['prior'],preprocessing=preprocessing,fit_seconds=fit_seconds,query_seconds=query_seconds,training_index_sha256=hashlib.sha256(tr.astype('int64').tobytes()).hexdigest(),device='cpu')
        if smoke:
            peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024;limit=int(Path('/sys/fs/cgroup/memory.max').read_text());seconds=300+1.5*5*(fit_seconds*559968/90000+query_seconds*439976/10000)
            host=baseline+1.3*max(0,peak-baseline)*559968/90000;summary.update(status='smoke_complete',resource_probe=dict(fit_rows=90000,query_rows=10000,full_seconds_projection=seconds,maximum_seconds=3600,baseline_rss=baseline,peak_rss=peak,host_projection=host,host_limit=limit,gate_passed=seconds<=3600 and host<=.8*limit,no_auc_selection=True))
            save();print('TAN_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True);return
        margin[va]=arrays[f'r49_tan_margin_foldval_f{f}'];oof[va]=arrays[f'r49_tan_foldval_f{f}'];save();print('TAN_FOLD_COMPLETE',f,flush=True)
    arrays['r49_tan_margin_oof']=margin;arrays['r49_tan_oof']=oof
    arrays['r49_tan_margin_test']=np.mean([arrays[f'r49_tan_margin_foldtest_f{f}'] for f in range(5)],axis=0)
    arrays['r49_tan_test']=expit(arrays['r49_tan_margin_test']+np.mean(logit(np.array(priors)))).astype('float32')
    records.append(dict(run_id='r49_tan',status='complete',oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),cv='stratified5fold42; all transforms and structure outer-fit-only',execution='Kaggle CPU',prediction_keys='r49_tan_oof,r49_tan_test'))
    summary.update(status='complete',seconds=time.monotonic()-began);save();signal.alarm(0);print('TAN_CV_COMPLETE',json.dumps(records),flush=True)


def run_saved_prediction_ensembles():
    """Research on existing OOF features; deliberately not nested base-model CV."""
    import hashlib, json, signal, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import sklearn
    from scipy.special import expit, logit
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    began = time.monotonic()
    mode = int(os.environ['FRAUD_ROUND'])
    prefix = f'r{mode}_'
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Ensemble budget')))
    signal.alarm(3300)
    out, inputs = Path('/kaggle/working'), Path('/kaggle/input')
    sources = [(12, 'r12_elastic_verified'), (20, 'r20_teacher_elastic'),
               (20, 'r20_residual_control'), (20, 'r20_distilled'),
               (10, 'r10_glm_boost'), (11, 'r11_e13_xgb_margin'), (14, 'r14_realmlp')]
    needed = set(n for n, _ in sources)
    if mode in (22,24,25,26,29,30,32,34,36,37,39,42,47,50,51,59):
        needed.add(21)
    if mode in (24,25,26,29,30,32,34,36,37,39,42,47,50,51,59):
        needed.add(22)
    if mode == 39:
        needed.update([37,38])
    if mode in (42,47,50,51,59):
        needed.add(37)
    if mode in (47,50,51,59):needed.add(42)
    if mode==50:needed.add(47)
    if mode==51:needed.update([47,48,50])
    if mode == 25:
        needed.add(23)
    if mode in (29,30):
        needed.add(27)
    if mode == 30:
        needed.update([28,29])
    if mode == 32:
        needed.add(31)
    if mode == 34:
        needed.add(33)
    if mode == 36:
        needed.add(35)
    stores, provenance = {}, {}
    for path in inputs.rglob('predictions.npz'):
        summary_path = path.with_name('summary.json')
        if not summary_path.exists():
            continue
        info = json.loads(summary_path.read_text())
        number = info.get('round')
        if number in needed:
            assert number not in stores, 'Ambiguous source archive'
            assert info['status'] == 'complete' and info['split_seed'] == 42 and info['folds'] == 5
            stores[number] = np.load(path, allow_pickle=False)
            provenance[str(number)] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                code_sha256=info['code_sha256'], fingerprints=info.get('fingerprints', info.get('sources', {}).get('20', {}).get('fingerprints')))
    assert set(stores) == needed, f'Missing attached archives: {needed - set(stores)}'
    reference = stores[20]
    arrays = {k: reference[k].copy() for k in ['train_id', 'test_id', 'target', 'fold']}
    y, fold = arrays['target'], arrays['fold']
    assert len(y) == 699960 and len(arrays['test_id']) == 299984
    for number, store in stores.items():
        for key in arrays:
            assert np.array_equal(store[key], arrays[key]), f'Source alignment {number}/{key}'
        assert provenance[str(number)]['fingerprints'] == provenance['20']['fingerprints']
    public_hashes = dict(oof='3468aaaeb7851739ec0de1e06b780da6d2777fcaeef638a6852c56e68e67a206',
        test='6c27aff7be744f7a0cc17809e0cd04fcdea0664234af88e3040a25235fb67906',
        fold_ids='1d459900f6c3a001ff971c09d9c607b383bdc732105c54701587189e52eeab45')
    public = {}
    for key, expected in public_hashes.items():
        matches = [p for p in inputs.rglob(key + '.npy') if hashlib.sha256(p.read_bytes()).hexdigest() == expected]
        assert len(matches) >= 1, f'Pinned GPT2 file missing: {key}'
        # Multiple paths are safe here: every candidate passed the exact same byte hash.
        matches=sorted(matches)
        public[key] = np.load(matches[0], allow_pickle=False)
    assert np.array_equal(public['fold_ids'], fold)
    names = [name for _, name in sources] + ['public_gpt2']
    x = np.column_stack([stores[n][name + '_oof'] for n, name in sources] + [expit(public['oof'])]).astype('float64')
    t = np.column_stack([stores[n][name + '_test'] for n, name in sources] + [expit(public['test'])]).astype('float64')
    assert np.isfinite(x).all() and np.isfinite(t).all() and np.all((x >= 0) & (x <= 1)) and np.all((t >= 0) & (t <= 1))
    baseline_weights = np.zeros(len(names)); baseline_weights[3] = .7; baseline_weights[-1] = .3
    baseline = ((x @ baseline_weights).astype('float32') if mode == 21 else
        stores[21]['r21_stack_mild_oof'] if mode == 22 else stores[22]['r22_rank_expanded_mild_oof'])
    baseline_test = ((t @ baseline_weights).astype('float32') if mode == 21 else
        stores[21]['r21_stack_mild_test'] if mode == 22 else stores[22]['r22_rank_expanded_mild_test'])
    baseline_reference=None
    if mode==30:
        base_round=int(os.environ['FRAUD_META_BASELINE_ROUND']);base_model=os.environ['FRAUD_META_BASELINE_MODEL']
        assert base_round in (22,29) and base_model.startswith(f'r{base_round}_')
        baseline=stores[base_round][base_model+'_oof'];baseline_test=stores[base_round][base_model+'_test']
        baseline_reference=dict(round=base_round,model=base_model,oof_auc=float(os.environ['FRAUD_META_BASELINE_AUC']),
            public_auc=float(os.environ['FRAUD_META_BASELINE_PUBLIC_AUC']))
    if mode in (39,42):
        baseline=stores[37]['r37_seedmean_mild_oof'];baseline_test=stores[37]['r37_seedmean_mild_test']
        baseline_reference=dict(round=37,model='r37_seedmean_mild',oof_auc=.9519859168831156,public_auc=.95224)
    if mode in (47,50,51,59):
        baseline=stores[42]['r42_rank_mild_oof'];baseline_test=stores[42]['r42_rank_mild_test']
        baseline_reference=dict(round=42,model='r42_rank_mild',oof_auc=.9520445786337849,public_auc=.95225)
    arrays[prefix+'champion_oof'], arrays[prefix+'champion_test'] = baseline, baseline_test
    baseline_auc = roc_auc_score(y, baseline)
    expected_baseline=baseline_reference['oof_auc'] if mode in (30,39,42,47,50,51,59) else {21:.9514134965379596,22:.9514887338249308,24:.951774631202291,25:.951774631202291,26:.951774631202291,29:.951774631202291,32:.951774631202291,34:.951774631202291,36:.951774631202291,37:.951774631202291}[mode]
    assert abs(baseline_auc-expected_baseline)<1e-8
    records, details = [], {}

    def record(name, pred, test_pred, config):
        pred, test_pred = pred.astype('float32'), test_pred.astype('float32')
        assert pred.shape == y.shape and test_pred.shape == arrays['test_id'].shape
        assert np.isfinite(pred).all() and np.isfinite(test_pred).all()
        assert np.all((pred >= 0) & (pred <= 1)) and np.all((test_pred >= 0) & (test_pred <= 1))
        arrays[name + '_oof'], arrays[name + '_test'] = pred, test_pred
        scores = [float(roc_auc_score(y[fold == f], pred[fold == f])) for f in range(5)]
        deltas = [v - roc_auc_score(y[fold == f], baseline[fold == f]) for f, v in enumerate(scores)]
        auc = float(roc_auc_score(y, pred))
        records.append(dict(run_id=name, status='complete', hypothesis=config['method'], config=json.dumps(config),
            split_seed=42, cv='five meta-folds on globally precomputed OOF; research only, not nested base CV',
            oof_auc=auc, fold_auc=json.dumps(scores), delta_vs_champion=auc-baseline_auc,
            fold_wins=int(sum(v > 0 for v in deltas)), prediction_keys=name+'_oof,'+name+'_test', execution='Kaggle CPU'))
        details[name] = dict(config=config, fold_deltas=deltas)
        print('ENSEMBLE_COMPLETE', name, auc, 'delta', auc-baseline_auc, flush=True)

    record(prefix+'champion', baseline, arrays[prefix+'champion_test'], dict(method='Frozen current champion reference'))

    if mode in (42,47,50,51,59):
        from scipy.optimize import minimize,nnls
        spec=json.loads(os.environ['FRAUD_MULTISOURCE_INPUTS']);external={}
        for item in spec['files']:
            matches=[p for p in inputs.rglob(item['fileName']) if hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']]
            assert len(matches)>=1,'Pinned multisource file unavailable: '+item['fileName']
            matches=sorted(matches)
            path=matches[0]
            if item['kind'] in ['oof','test']:external[item['model']+'_'+item['kind']]=np.load(path,allow_pickle=False)
            elif item['kind'] in ['oof_csv','test_csv']:
                key=item['kind'].split('_')[0];frame=pd.read_csv(path)
                assert list(frame)==['id','is_fraud'] and frame.id.is_unique and np.array_equal(frame.id,arrays['train_id' if key=='oof' else 'test_id'])
                external[item['model']+'_'+key]=frame.is_fraud.to_numpy(dtype='float64')
            elif item['kind']=='archive':
                with np.load(path,allow_pickle=False) as a:
                    for k in ['train_id','test_id','fold']:assert np.array_equal(a[k],arrays[k])
                    external[item['model']+'_oof']=a[item.get('oof_key','oof')];external[item['model']+'_test']=a[item.get('test_key','test')]
            elif item['kind']=='fold':assert np.array_equal(np.load(path,allow_pickle=False),fold)
        for key,value in external.items():arrays['input_'+key]=value
        parent=json.loads(Path(provenance['37']['path']).with_name('summary.json').read_text())
        old_extra=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm'];matrices={}
        ranklog=lambda v:logit(np.clip(rankdata(v,method='average')/(len(v)+1),1e-6,1-1e-6))
        for suffix,core in [('_oof',x),('_test',t)]:
            columns=[core]+[stores[22]['external_'+k+suffix][:,None] for k in old_extra]
            columns += [stores[37]['input_bank_'+k+suffix][:,None] for k in parent['expansion_sources']['models']]
            a=np.column_stack(columns);assert a.shape[1]==21
            a=np.column_stack([ranklog(a[:,j]) for j in range(21)])
            lm=.5*a[:,12]+.5*ranklog(stores[37]['input_lm7'+suffix])
            extra=[]
            for k in spec['retained_models']:
                v=external[k+suffix];assert v.shape==(len(y) if suffix=='_oof' else len(arrays['test_id']),) and np.isfinite(v).all()
                extra.append(ranklog(v))
            matrices[suffix]=np.column_stack([a,lm]+extra)
        names=list(parent['details']['r37_seedmean_mild']['config']['inputs'])+spec['retained_models']
        groups=['glm','glm','boosted_tree','boosted_tree','boosted_tree','boosted_tree','neural','lm','ebm','ebm','glm','glm','lm','boosted_tree','boosted_tree','boosted_tree','neural','ebm','boosted_tree','tree','neural','lm']
        groups += [next(m['family'] for m in spec['models'] if m['name']==k) for k in spec['retained_models']]
        assert len(groups)==len(names)==matrices['_oof'].shape[1]
        def fit_one(a,labels,C,variant):
            scaler=StandardScaler().fit(a);factor=np.array([1/np.sqrt(groups.count(g)) for g in groups]) if variant=='family' else np.ones(a.shape[1])
            design=scaler.transform(a)*factor
            if variant=='nonnegative':
                penalty=1/(C*len(labels))
                def objective(theta):
                    margin=design@theta[:-1]+theta[-1];res=expit(margin)-labels
                    loss=float(np.mean(np.logaddexp(0,margin)-labels*margin)+.5*penalty*np.dot(theta[:-1],theta[:-1]))
                    return loss,np.r_[design.T@res/len(labels)+penalty*theta[:-1],res.mean()]
                start=np.r_[np.zeros(a.shape[1]),logit(float(labels.mean()))]
                result=minimize(objective,start,method='L-BFGS-B',jac=True,bounds=[(0,None)]*a.shape[1]+[(None,None)],options=dict(maxiter=1000,ftol=1e-14,gtol=1e-9,maxls=40))
                theta=result.x.copy();polish=0
                for polish in range(31):
                    current,g=objective(theta);w=theta[:-1]
                    kkt=float(max(np.max(np.where(w>1e-10,abs(g[:-1]),np.maximum(-g[:-1],0))),abs(g[-1])))
                    if kkt<1e-8:break
                    assert polish<30, ('Constrained Newton polish did not converge',kkt)
                    probability=expit(design@w+theta[-1]);variance=probability*(1-probability);hbb=float(variance.mean())
                    assert hbb>0
                    cross=design.T@variance/len(labels)
                    schur=(design.T*variance)@design/len(labels)+penalty*np.eye(len(w))-np.outer(cross,cross)/hbb
                    schur=(schur+schur.T)/2;chol=np.linalg.cholesky(schur)
                    rhs=schur@w-g[:-1]+cross*g[-1]/hbb
                    following=nnls(chol.T,np.linalg.solve(chol,rhs),maxiter=3000)[0]
                    direction=np.r_[following-w,-(g[-1]+cross@(following-w))/hbb]
                    assert float(g@direction)<0
                    alpha=1.
                    for backtrack in range(40):
                        trial=theta+alpha*direction;value,_=objective(trial)
                        if value<=current+1e-4*alpha*float(g@direction):break
                        alpha*=.5
                    else:raise AssertionError('Constrained Newton line search failed')
                    assert np.all(trial[:-1]>=-1e-14);trial[:-1]=np.maximum(trial[:-1],0);theta=trial
                w,b=theta[:-1],float(theta[-1]);assert kkt<1e-6
                solver=dict(name='L-BFGS-B plus constrained Newton/NNLS',iterations=int(result.nit),polish_iterations=int(polish),max_kkt_residual=kkt)
            else:
                m=LogisticRegression(C=C,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(design,labels);assert m.n_iter_[0]<300
                w,b=m.coef_[0],float(m.intercept_[0]);solver=dict(name='newton-cholesky',iterations=int(m.n_iter_[0]))
            return dict(fit_rows=len(labels),coefficients=w.tolist(),intercept=b,scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),feature_multipliers=factor.tolist(),solver=solver)
        def predict(a,m):return expit(((a-np.array(m['scaler_mean']))/np.array(m['scaler_scale'])*np.array(m['feature_multipliers']))@np.array(m['coefficients'])+m['intercept'])
        recipes=[('rank_strong',.01,'standard'),('rank_mild',1.,'standard'),('family',.01,'family'),('nonnegative',.01,'nonnegative')] if mode==42 else [('rank_mild',1.,'standard'),('secondary_baseline',1.,'standard'),('secondary_expanded',1.,'standard')]
        if mode in (47,50,51,59):
            from sklearn.model_selection import StratifiedKFold
            assert len(names)=={47:32,50:33,51:35,59:30+len(spec["retained_models"])-8}[mode] and names[:30]==json.loads(Path(provenance['42']['path']).with_name('summary.json').read_text())['names']
            secondary=np.empty(len(y),dtype='int8')
            for f,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261104).split(np.zeros(len(y)),y)):secondary[va]=f
            arrays['secondary_fold']=secondary
        for tag,C,variant in recipes:
            pred=np.full(len(y),np.nan);models=[]
            split=secondary if mode in (47,50,51,59) and tag.startswith('secondary_') else fold
            width={47:30,50:32,51:33,59:30}[mode] if mode in (47,50,51,59) and tag=='secondary_baseline' else len(names)
            for f in range(5):
                tr,va=split!=f,split==f;m=fit_one(matrices['_oof'][tr,:width],y[tr],C,variant);m['fold']=f;models.append(m)
                pred[va]=predict(matrices['_oof'][va,:width],m)
            final=fit_one(matrices['_oof'][:,:width],y,C,variant);test=predict(matrices['_test'][:,:width],final)
            record(prefix+tag,pred,test,dict(method=('E54 fixed count-matched view ' if mode==51 else 'E55 fixed cumulative generative view ' if mode==50 else 'E63 pinned foundation-model additions ' if mode==59 else 'E53 fixed cumulative coverage ' if mode==47 else 'E48/E49 cumulative multisource ')+variant,C=C,variant=variant,inputs=names[:width],families=groups[:width],meta_split_seed=20261104 if mode in (47,50,51,59) and tag.startswith('secondary_') else 42,fold_models=models,full_model=final))
            if variant!='standard':record(prefix+tag+'_half',.5*baseline+.5*arrays[prefix+tag+'_oof'],.5*baseline_test+.5*arrays[prefix+tag+'_test'],dict(method='Fixed half new stability variant and accepted champion',member=prefix+tag,weight=.5))
        if mode==51:
            for weight in [.05,.10,.20]:record(prefix+'tail_count_'+str(int(weight*100)),(1-weight)*baseline+weight*stores[48]['r48_tail_countmatched_oof'],(1-weight)*baseline_test+weight*stores[48]['r48_tail_countmatched_test'],dict(method='E54 fixed probability addition of cumulative count-matched tail model',weight=weight,member='r48_tail_countmatched'))
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=mode,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),baseline_reference=baseline_reference,details=details,names=names,families=groups,sources=provenance,public_hashes=public_hashes,expansion_sources=spec,candidates=[],
            versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on global saved OOF, not fully nested base fitting. Frozen cumulative source bundle; no public-score tuning. Secondary meta split reuses base OOF and does not establish outer base isolation.')
        if mode in (47,50,51,59):
            pa,pb=arrays[prefix+'secondary_baseline_oof'],arrays[prefix+'secondary_expanded_oof']
            gain=float(roc_auc_score(y,pb)-roc_auc_score(y,pa));fd=[float(roc_auc_score(y[secondary==f],pb[secondary==f])-roc_auc_score(y[secondary==f],pa[secondary==f])) for f in range(5)]
            summary['secondary_meta_validation']=dict(seed=20261104,gain=gain,fold_deltas=fd,passed=gain>0 and sum(v>0 for v in fd)>=4)
        if mode in (50,51):
            parent_number=47 if mode==50 else 50
            control=stores[parent_number][f'r{parent_number}_rank_mild_oof'];candidate=arrays[prefix+'rank_mild_oof']
            gain=float(roc_auc_score(y,candidate)-roc_auc_score(y,control));wins=sum(roc_auc_score(y[fold==f],candidate[fold==f])>roc_auc_score(y[fold==f],control[fold==f]) for f in range(5))
            summary['incremental_family_validation']=dict(gain=gain,fold_wins=int(wins),control=f'r{parent_number}_rank_mild',passed=gain>0 and wins>=4)
        if mode==51:
            native={}
            for kind in ['control','tail']:
                left,right=[stores[48][f'r48_{kind}_{policy}_oof'] for policy in ['matched','countmatched']]
                native[kind]=dict(matched_auc=float(roc_auc_score(y,left)),countmatched_auc=float(roc_auc_score(y,right)),gain=float(roc_auc_score(y,right)-roc_auc_score(y,left)),fold_deltas=[float(roc_auc_score(y[fold==f],right[fold==f])-roc_auc_score(y[fold==f],left[fold==f])) for f in range(5)])
            summary['native_count_policy_comparison']=native
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text('[]');print('MULTISOURCE_STACKS_COMPLETE',flush=True)
        return
    if mode==39:
        expected=json.loads(os.environ['FRAUD_SUPPORT_PARENT_CODES'])
        for number in needed:assert provenance[str(number)]['code_sha256']==expected[str(number)], 'Pinned parent source changed'
        parent=json.loads(Path(provenance['37']['path']).with_name('summary.json').read_text())
        spec=parent['expansion_sources'];bank=stores[37];new=stores[38]
        members=['r38_'+k for k in ['control_full','control_matched','support_full','support_matched']]
        excluded={k:[f for f in range(5) if np.ptp(new[f'{k}_foldval_f{f}'])<=1e-8 or np.ptp(new[f'{k}_foldtest_f{f}'])<=1e-8] for k in members}
        excluded={k:v for k,v in excluded.items() if v};viable=[k for k in members if k not in excluded]
        assert viable, 'No nonconstant round38 prediction path'
        extra=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        matrices={};ranklog=lambda v:logit(np.clip(rankdata(v,method='average')/(len(v)+1),1e-6,1-1e-6))
        for suffix,core in [('_oof',x),('_test',t)]:
            columns=[core]+[stores[22]['external_'+k+suffix][:,None] for k in extra]
            columns += [bank['input_bank_'+k+suffix][:,None] for k in spec['models']]
            a=np.column_stack(columns);assert a.shape[1]==21
            a=np.column_stack([ranklog(a[:,j]) for j in range(21)])
            lm=.5*a[:,12]+.5*ranklog(bank['input_lm7'+suffix])
            matrices[suffix]=np.column_stack([a,lm]+[ranklog(new[k+suffix]) for k in viable])
            assert matrices[suffix].shape[1]==22+len(viable)
        names=list(parent['details']['r37_seedmean_mild']['config']['inputs'])+viable
        assert len(names)==22+len(viable)
        for member in members:
            record(prefix+'native_'+member[4:],new[member+'_oof'],new[member+'_test'],dict(method='Audited round38 base reference',member=member))
            for weight in [.05,.10,.20]:
                record(prefix+member[4:]+'_'+str(int(weight*100)).zfill(2),(1-weight)*baseline+weight*new[member+'_oof'],
                    (1-weight)*baseline_test+weight*new[member+'_test'],dict(method='Fixed probability addition to accepted round37 champion',member=member,weight=weight))
        for C in [.01,1.]:
            zo,zt=matrices['_oof'],matrices['_test'];pred=np.full(len(y),np.nan);models=[]
            for f in range(5):
                tr,va=fold!=f,fold==f;scaler=StandardScaler().fit(zo[tr])
                model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(scaler.transform(zo[tr]),y[tr])
                assert model.n_iter_[0]<300
                pred[va]=model.predict_proba(scaler.transform(zo[va]))[:,1]
                models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
            scaler=StandardScaler().fit(zo);model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(scaler.transform(zo),y)
            assert model.n_iter_[0]<300
            record(prefix+'rank_'+('strong' if C==.01 else 'mild'),pred,model.predict_proba(scaler.transform(zt))[:,1],dict(method='All22 accepted bank streams plus nonconstant round38 paths; constant-path failures retained separately; research global-OOF stack',C=C,inputs=names,fold_models=models,
                full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=39,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),baseline_reference=baseline_reference,excluded_constant_paths=excluded,details=details,names=names,sources=provenance,public_hashes=public_hashes,candidates=[],
            versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('"""Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV of global saved OOF; not fully nested. Fixed probability additions and two fixed stack penalties; independent audit and explicit locked submission review required.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text('[]')
        print('SUPPORT_COMPARISON_COMPLETE',flush=True)
        return

    if mode == 37:
        spec=json.loads(os.environ['FRAUD_EXPANSION_SOURCES'])
        external={}
        for item in spec['files']:
            if not item['local'].endswith('.npy'):continue
            paths=[p for p in inputs.rglob(item['fileName']) if hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']]
            assert len(paths)==1, 'Pinned input missing/ambiguous: '+item['fileName']
            v=np.load(paths[0],allow_pickle=False);key=item['local'][:-4]
            assert v.shape==(len(y) if key.endswith('_oof') else len(arrays['test_id']),) and np.isfinite(v).all()
            external[key]=v;arrays['input_'+key]=v
        ext=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        core_o=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext])
        core_t=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext])
        parent=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        base_names=parent['names'];assert len(base_names)==13
        bank_o=np.column_stack([core_o]+[external['bank_'+n+'_oof'][:,None] for n in spec['models']])
        bank_t=np.column_stack([core_t]+[external['bank_'+n+'_test'][:,None] for n in spec['models']])
        bank_names=base_names+['bank_'+n for n in spec['models']]
        fitted_details={}
        ranklog=lambda v:logit(np.clip(rankdata(v,method='average')/(len(v)+1),1e-6,1-1e-6))
        for view in ['bank','full','seedmean']:
            zo=np.column_stack([ranklog(bank_o[:,j]) for j in range(bank_o.shape[1])])
            zt=np.column_stack([ranklog(bank_t[:,j]) for j in range(bank_t.shape[1])])
            names=list(bank_names)
            if view!='bank':
                lo,lt=ranklog(external['lm7_oof']),ranklog(external['lm7_test'])
                if view=='seedmean':
                    lo=.5*lo+.5*ranklog(core_o[:,-1]);lt=.5*lt+.5*ranklog(core_t[:,-1])
                zo=np.column_stack([zo,lo]);zt=np.column_stack([zt,lt]);names.append('lm7' if view=='full' else 'lm_family_equal_logit_rank')
            for C in [.01,1.]:
                pred=np.full(len(y),np.nan);models=[]
                for f in range(5):
                    tr,va=fold!=f,fold==f;scaler=StandardScaler().fit(zo[tr])
                    model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(scaler.transform(zo[tr]),y[tr])
                    assert model.n_iter_[0]<300
                    pred[va]=model.predict_proba(scaler.transform(zo[va]))[:,1]
                    models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
                scaler=StandardScaler().fit(zo);model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=300,tol=1e-9).fit(scaler.transform(zo),y)
                assert model.n_iter_[0]<300
                name=prefix+view+'_'+('strong' if C==.01 else 'mild')
                record(name,pred,model.predict_proba(scaler.transform(zt))[:,1],dict(method='E44/E45 fixed expanded bank '+view,C=C,inputs=names,fold_models=models,full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
        best=max(records,key=lambda r:r['oof_auc']);candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=mode,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),details=details,names=bank_names,sources=provenance,public_hashes=public_hashes,expansion_sources=spec,candidates=[candidate],versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,limitation='Global base OOF research meta CV, not fully nested. Published base stopping and refit policies remain source limitations.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2));return

    if mode == 30:
        lm=stores[28];ls=json.loads(Path(provenance['28']['path']).with_name('summary.json').read_text())
        assert len(ls['c1_progress'])==5 and ls['lm_config']['model_file_sha256']=='e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b'
        assert ls['original_pretraining']['fit_rows']==20000 and ls['original_pretraining']['epochs']==20
        lo,lt=lm['r28_distillm_oof'],lm['r28_distillm_test']
        record(prefix+'lm_native',lo,lt,dict(method='Complete independent DistilGPT2 scalar reference'))
        for w in [.05,.10,.20]:
            record(prefix+'fixed_'+str(int(w*100)).zfill(3),(1-w)*baseline+w*lo,(1-w)*baseline_test+w*lt,
                dict(method='Fixed current accepted champion/independent LM probability addition',lm_weight=w))
        ext=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        ax=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext]+[stores[27]['r27_neural_'+k+'_oof'][:,None] for k in ['d10','d30']]+[lo[:,None]])
        at=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext]+[stores[27]['r27_neural_'+k+'_test'][:,None] for k in ['d10','d30']]+[lt[:,None]])
        parent=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        names=parent['names']+['r27_neural_d10','r27_neural_d30','r28_distillm'];assert len(names)==ax.shape[1]==16
        zx=np.column_stack([logit(np.clip(rankdata(ax[:,j],method='average')/(len(ax)+1),1e-6,1-1e-6)) for j in range(16)])
        zt=np.column_stack([logit(np.clip(rankdata(at[:,j],method='average')/(len(at)+1),1e-6,1-1e-6)) for j in range(16)])
        fx=np.column_stack([lm[f'lm_field_{j:02d}_oof'] for j in range(24)])
        ft=np.column_stack([lm[f'lm_field_{j:02d}_test'] for j in range(24)])
        assert np.isfinite(fx).all() and np.isfinite(ft).all()
        field_names=['lm_column_'+c for c in ls['field_names']]
        for view,u,v,inputs in [('scalar',zx,zt,names),('fields',np.column_stack([zx,np.clip(fx,-50,50)]),np.column_stack([zt,np.clip(ft,-50,50)]),names+field_names)]:
            for C in [.01,1.]:
                pred,models=np.full(len(y),np.nan),[]
                for f in range(5):
                    tr,va=fold!=f,fold==f;scaler=StandardScaler().fit(u[tr])
                    model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(u[tr]),y[tr])
                    assert model.n_iter_[0]<200
                    pred[va]=model.predict_proba(scaler.transform(u[va]))[:,1]
                    models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                        scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
                scaler=StandardScaler().fit(u);model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(u),y)
                assert model.n_iter_[0]<200
                record(prefix+view+'_'+('strong' if C==.01 else 'mild'),pred,model.predict_proba(scaler.transform(v))[:,1],
                    dict(method='E29 rank-bank stack plus retained class-conditional column evidence' if view=='fields' else 'E29 scalar LM addition to full rank bank',
                        C=C,inputs=inputs,view=view,field_clip=50 if view=='fields' else None,fold_models=models,
                        full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
        best=max(records,key=lambda r:r['oof_auc']);candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=30,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),baseline_reference=baseline_reference,
            details=details,names=names,field_names=field_names,sources=provenance,public_hashes=public_hashes,candidates=[candidate],
            versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on globally precomputed OOF; original-only LM pretraining and each outer-excluded base are genuine, but learned meta CV is not fully nested.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('COLUMN_EVIDENCE_ENSEMBLES_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    if mode in (29,32,34,36):
        source_number={29:27,32:31,34:33,36:35}[mode]
        tag={29:"nn",32:"smooth",34:"cleanlab",36:"negative"}[mode]
        kinds={29:["d10","d30"],32:["l2x1","l2x10"],34:["weighted","pruned"],36:["pruned","weighted"]}[mode]
        member_keys=[{29:"r27_neural_",32:"r31_smooth_",34:"r33_cleanlab_",36:"r35_negative_"}[mode]+k for k in kinds]
        weight_key={29:"neural_weight",32:"smooth_weight",34:"cleanlab_weight",36:"negative_weight"}[mode]
        neural=stores[source_number];ns=json.loads(Path(provenance[str(source_number)]['path']).with_name('summary.json').read_text())
        assert ns['feature_release']=='C2' and len(ns['c1_progress'])==5
        for f in range(5):
            p=ns['c1_progress'][str(f)];assert p['features']==909 and p['device']=='cuda:0'
            assert p['fit_rows']==(p['quality_diagnostics']['kept_rows'] if mode==36 else 559968)
            if mode==29:
                for stage in ['probe','refit']:assert p['teacher_certificates'][stage]['max_kkt_residual']<1e-5
            elif mode==32:
                assert p['baseline_certificate']['max_kkt_residual']<1e-5
                for key in member_keys:assert p['models'][key]['max_kkt_residual']<1e-5
            else:
                assert ns['versions']['cleanlab']=='2.9.0'
                if mode==36:
                    assert p['quality_diagnostics']['removed_positive']==0 and p['outer_training_rows']==559968
                else:
                    assert len(p['inner_folds'])==3
                for key in member_keys:
                    assert p['models'][key]['max_kkt_residual']<1e-5 and p['models'][key]['weighted']
        for kind,key in zip(kinds,member_keys):
            record(prefix+tag+'_'+kind,neural[key+'_oof'],neural[key+'_test'],
                dict(method={29:'Complete preregistered neural reference',32:'Complete E39 cumulative smooth reference',34:'Complete E42 nested Cleanlab reference',36:'Complete E43 negative-only Cleanlab reference'}[mode],member=key))
        no=(neural[member_keys[0]+'_oof']+neural[member_keys[1]+'_oof'])/2
        nt=(neural[member_keys[0]+'_test']+neural[member_keys[1]+'_test'])/2
        record(prefix+tag+'_mean',no,nt,dict(method='Fixed mean of two preregistered regularizations'))
        for w in [.05,.10,.20]:
            record(prefix+'fixed_'+str(int(w*100)).zfill(3),(1-w)*baseline+w*no,(1-w)*baseline_test+w*nt,
                dict(method='Fixed champion/mean new-member probability addition',**{weight_key:w}))
            if mode == 36:
                for kind,key in zip(kinds,member_keys):
                    record(prefix+kind+'_'+str(int(w*100)).zfill(3),
                        (1-w)*baseline+w*neural[key+'_oof'],(1-w)*baseline_test+w*neural[key+'_test'],
                        dict(method='Fixed champion/negative-only Cleanlab member probability addition',negative_weight=w,member=key))
        ext=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        ax=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext]+[neural[key+'_oof'][:,None] for key in member_keys])
        at=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext]+[neural[key+'_test'][:,None] for key in member_keys])
        parent=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        names=parent['names']+member_keys;assert len(names)==ax.shape[1]==15
        zx=np.column_stack([logit(np.clip(rankdata(ax[:,j],method='average')/(len(ax)+1),1e-6,1-1e-6)) for j in range(15)])
        zt=np.column_stack([logit(np.clip(rankdata(at[:,j],method='average')/(len(at)+1),1e-6,1-1e-6)) for j in range(15)])
        for C in [.01,1.]:
            pred,models=np.full(len(y),np.nan),[]
            for f in range(5):
                tr,va=fold!=f,fold==f;scaler=StandardScaler().fit(zx[tr])
                model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx[tr]),y[tr])
                assert model.n_iter_[0]<200
                pred[va]=model.predict_proba(scaler.transform(zx[va]))[:,1]
                models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                    scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
            scaler=StandardScaler().fit(zx);model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx),y)
            assert model.n_iter_[0]<200
            record(prefix+'rank_'+('strong' if C==.01 else 'mild'),pred,model.predict_proba(scaler.transform(zt))[:,1],
                dict(method='15-stream rank-logit stack retaining full previous bank plus two new members',C=C,inputs=names,fold_models=models,
                    full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
        best=max(records,key=lambda r:r['oof_auc']);candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=mode,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),details=details,names=names,sources=provenance,public_hashes=public_hashes,
            candidates=[candidate],versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on globally precomputed OOF; each new base excludes its scored outer fold, but this is not nested base CV.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('NEW_MEMBER_ENSEMBLES_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    if mode == 26:
        import lightgbm as lgb
        ext_names=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        ax=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext_names])
        at=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext_names])
        parent=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        anchor=parent['details']['r22_rank_expanded_mild']['config'];names=anchor['inputs']
        zx=np.column_stack([logit(np.clip(rankdata(ax[:,j],method='average')/(len(ax)+1),1e-6,1-1e-6)) for j in range(13)])
        zt=np.column_stack([logit(np.clip(rankdata(at[:,j],method='average')/(len(at)+1),1e-6,1-1e-6)) for j in range(13)])
        comp=next(p.parent for p in inputs.rglob('train.csv') if (p.parent/'sample_submission.csv').exists())
        assert hashlib.sha256((comp/'train.csv').read_bytes()).hexdigest()==provenance['20']['fingerprints']['train']
        assert hashlib.sha256((comp/'test.csv').read_bytes()).hexdigest()==provenance['20']['fingerprints']['test']
        raw,rawtest=pd.read_csv(comp/'train.csv'),pd.read_csv(comp/'test.csv')
        assert np.array_equal(raw.id,arrays['train_id']) and np.array_equal(raw.is_fraud,y) and np.array_equal(rawtest.id,arrays['test_id'])
        columns=[c for c in raw if c not in ['id','is_fraud']];assert len(columns)==24
        cats=[c for c in columns if raw[c].dtype=='object']
        categorical_indices=[13+columns.index(c) for c in cats]
        # Interface check: external init_score must not be added by predict().
        probe=lgb.train(dict(objective='binary',verbosity=-1,num_threads=2,min_data_in_leaf=2000,boost_from_average=False),
            lgb.Dataset(np.zeros((1000,1)),label=np.r_[np.ones(200),np.zeros(800)],init_score=np.full(1000,logit(.2))),num_boost_round=1)
        assert np.abs(probe.predict(np.zeros((1000,1)),raw_score=True)).max()<1e-5
        def raw_features(ids,test=False,maps=None):
            frame=rawtest.iloc[ids] if test else raw.iloc[ids]
            return np.column_stack([frame[c].map(maps[c]).fillna(-1).to_numpy(dtype='float32') if c in cats else
                pd.to_numeric(frame[c],errors='coerce').fillna(-999).to_numpy(dtype='float32') for c in columns])
        for minimum in [1000,5000]:
            pred,models=np.full(len(y),np.nan),[]
            for f in [0,1,2,3,4,'all']:
                tr=np.arange(len(y)) if f=='all' else np.flatnonzero(fold!=f)
                m=anchor['full_model'] if f=='all' else next(v for v in anchor['fold_models'] if v['fold']==f)
                mean,scale=np.array(m['scaler_mean']),np.array(m['scaler_scale']);coefficient=np.array(m['coefficients'])
                za=m['intercept']+((zx[tr]-mean)/scale)@coefficient
                maps={c:{v:i for i,v in enumerate(raw.iloc[tr][c].dropna().unique())} for c in cats}
                fit=np.column_stack([zx[tr],raw_features(tr,maps=maps),za]).astype('float32');assert fit.shape[1]==38
                parameters=dict(objective='binary',learning_rate=.03,num_leaves=4,max_depth=3,min_data_in_leaf=minimum,
                    lambda_l2=50,max_bin=128,feature_fraction=1.,bagging_fraction=.8,bagging_freq=1,boost_from_average=False,
                    num_threads=2,seed=20261110,deterministic=True,force_col_wise=True,verbosity=-1)
                booster=lgb.train(parameters,lgb.Dataset(fit,label=y[tr],init_score=za,categorical_feature=categorical_indices),num_boost_round=200)
                model_info=dict(fold=f,fit_rows=len(tr),iterations=booster.current_iteration(),
                    max_tree_leaves=max(v['num_leaves'] for v in booster.dump_model()['tree_info']),
                    categorical_sizes={c:len(v) for c,v in maps.items()})
                assert 1<=model_info['iterations']<=200 and model_info['max_tree_leaves']<=4
                models.append(model_info)
                if f=='all':
                    zb=m['intercept']+((zt-mean)/scale)@coefficient
                    assert np.max(np.abs(expit(zb)-baseline_test))<2e-7
                    query=np.column_stack([zt,raw_features(np.arange(len(zt)),test=True,maps=maps),zb]).astype('float32')
                    test_pred=expit(zb+booster.predict(query,raw_score=True))
                else:
                    va=np.flatnonzero(fold==f);zb=m['intercept']+((zx[va]-mean)/scale)@coefficient
                    assert np.max(np.abs(expit(zb)-baseline[va]))<2e-7
                    query=np.column_stack([zx[va],raw_features(va,maps=maps),zb]).astype('float32')
                    pred[va]=expit(zb+booster.predict(query,raw_score=True))
                print('CONDITIONAL_META_FOLD_COMPLETE',minimum,f,flush=True)
                del fit,query,booster
            record(prefix+'residual_'+str(minimum),pred,test_pred,dict(method='E35 tiny residual trees on frozen stack margin, rank logits and raw24 columns',
                min_data_in_leaf=minimum,parameters=parameters,input_columns=names+columns+['anchor_margin'],categorical_indices=categorical_indices,fold_models=models))
        best=max(records,key=lambda r:r['oof_auc']);candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=26,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),details=details,names=names,sources=provenance,public_hashes=public_hashes,
            candidates=[candidate],versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,lightgbm=lgb.__version__),
            init_score_api_check_passed=True,settings=dict(rounds=200,min_leaf=[1000,5000],raw_features=24,prediction_features=13,anchor_margin=True),
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on precomputed OOF; raw categorical maps fit only meta-training rows; fixed rounds, no held-out stopping or new base refits.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('CONDITIONAL_STACK_BATCH_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    if mode == 25:
        foundation=stores[23]
        fs=json.loads(Path(provenance['23']['path']).with_name('summary.json').read_text())
        assert fs['feature_release']=='C2' and len(fs['c1_progress'])==5
        for f in range(5):
            p=fs['c1_progress'][str(f)];ctx=foundation[f'tabicl_context_index_f{f}']
            assert p['features']==909 and p['model_features']==92 and p['fit_rows']==559968 and p['device'].startswith('cuda')
            assert p['teacher_certificate']['max_kkt_residual']<1e-5
            assert len(ctx)==len(np.unique(ctx))==20000 and not np.any(fold[ctx]==f)
        fo,ft=foundation['r23_tabicl_oof'],foundation['r23_tabicl_test']
        record(prefix+'tabicl',fo,ft,dict(method='Complete five-fold TabICLv2 reference; no new base fitting'))
        for weight in [.05,.10,.20]:
            record(prefix+'fixed_'+str(int(weight*100)).zfill(3),(1-weight)*baseline+weight*fo,
                (1-weight)*baseline_test+weight*ft,dict(method='Fixed current-champion/TabICL probability blend',tabicl_weight=weight))
        ext_names=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        ax=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext_names]+[fo[:,None]])
        at=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext_names]+[ft[:,None]])
        parent=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        names=parent['names']+['r23_tabicl'];assert len(names)==ax.shape[1]==14
        zx=np.column_stack([logit(np.clip(rankdata(ax[:,j],method='average')/(len(ax)+1),1e-6,1-1e-6)) for j in range(14)])
        zt=np.column_stack([logit(np.clip(rankdata(at[:,j],method='average')/(len(at)+1),1e-6,1-1e-6)) for j in range(14)])
        for C in [.01,1.]:
            pred,models=np.full(len(y),np.nan),[]
            for f in range(5):
                tr,va=fold!=f,fold==f;scaler=StandardScaler().fit(zx[tr])
                model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx[tr]),y[tr])
                assert model.n_iter_[0]<200
                pred[va]=model.predict_proba(scaler.transform(zx[va]))[:,1]
                models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                    scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
            scaler=StandardScaler().fit(zx);model=LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx),y)
            assert model.n_iter_[0]<200
            record(prefix+'rank_'+('strong' if C==.01 else 'mild'),pred,model.predict_proba(scaler.transform(zt))[:,1],
                dict(method='14-stream rank-logit L2 stack adding complete foundation OOF',C=C,inputs=names,fold_models=models,
                    full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
        best=max(records,key=lambda r:r['oof_auc'])
        candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=25,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),details=details,names=names,sources=provenance,public_hashes=public_hashes,
            candidates=[candidate],versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
            foundation_correlation_with_champion=float(np.corrcoef(fo,baseline)[0,1]),
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Foundation base OOF excludes outer labels; learned meta-model uses globally precomputed OOF and is research meta CV, not nested base CV.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('FOUNDATION_ENSEMBLES_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    if mode == 24:
        from scipy.optimize import minimize, check_grad
        ext_names=['ebm_dig','ebm_i25_bag4','glm_ohk2_bag','glm_dl_s50_bag','megayak_lm']
        ax=np.column_stack([x]+[stores[22]['external_'+n+'_oof'][:,None] for n in ext_names])
        at=np.column_stack([t]+[stores[22]['external_'+n+'_test'][:,None] for n in ext_names])
        source_summary=json.loads(Path(provenance['22']['path']).with_name('summary.json').read_text())
        anchor=source_summary['details']['r22_rank_expanded_mild']['config']
        names=anchor['inputs'];assert len(names)==13 and ax.shape[1]==13
        zx=np.column_stack([logit(np.clip(rankdata(ax[:,j],method='average')/(len(ax)+1),1e-6,1-1e-6)) for j in range(13)])
        zt=np.column_stack([logit(np.clip(rankdata(at[:,j],method='average')/(len(at)+1),1e-6,1-1e-6)) for j in range(13)])
        def objective(w,d,prior,penalty):
            margin=d@w
            value=np.logaddexp(0,-margin).mean()+penalty*.5*np.sum((w-prior)**2)
            gradient=-(d.T@expit(-margin))/len(d)+penalty*(w-prior)
            return float(value),gradient
        toy=np.array([[1.,-.5],[-.2,1.1],[.5,.3]])
        error=check_grad(lambda w:objective(w,toy,np.zeros(2),.1)[0],lambda w:objective(w,toy,np.zeros(2),.1)[1],np.array([.2,-.1]))
        assert error<1e-6
        pair_meta={}
        for penalty in [.01,.1]:
            pred=np.full(len(y),np.nan);fitted=[]
            for f in [0,1,2,3,4,'all']:
                tr=np.arange(len(y)) if f=='all' else np.flatnonzero(fold!=f)
                m=anchor['full_model'] if f=='all' else next(m for m in anchor['fold_models'] if m['fold']==f)
                mean,scale=np.array(m['scaler_mean']),np.array(m['scaler_scale'])
                train=(zx[tr]-mean)/scale;prior=np.array(m['coefficients'])
                rng=np.random.default_rng(20261110+(9 if f=='all' else f))
                pos=np.flatnonzero(y[tr]==1);neg=np.flatnonzero(y[tr]==0)
                pi=rng.choice(pos,1000000,replace=True);ni=rng.choice(neg,1000000,replace=True)
                differences=(train[pi]-train[ni]).astype('float64')
                assert np.isfinite(differences).all()
                initial=objective(prior,differences,prior,penalty)[0]
                result=minimize(objective,prior,args=(differences,prior,penalty),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=100,ftol=1e-10,gtol=1e-6,maxls=30))
                residual=float(np.abs(result.jac).max());assert result.success and residual<1e-4
                assert result.fun<=initial+1e-10
                train_score=train@result.x;intercept=float(m['intercept'])
                for _ in range(50):
                    prob=expit(train_score+intercept);gradient=(prob-y[tr]).mean()
                    if abs(gradient)<1e-10:break
                    intercept-=float(gradient/np.maximum((prob*(1-prob)).mean(),1e-12))
                assert abs((expit(train_score+intercept)-y[tr]).mean())<1e-8
                meta=dict(fold=f,fit_rows=len(tr),pairs=1000000,seed=20261110+(9 if f=='all' else f),
                    coefficients=result.x.tolist(),intercept=intercept,scaler_mean=mean.tolist(),scaler_scale=scale.tolist(),
                    iterations=int(result.nit),max_gradient=residual,initial_pair_loss=initial,final_pair_loss=float(result.fun))
                fitted.append(meta)
                if f=='all':test_pred=expit(((zt-mean)/scale)@result.x+intercept)
                else:
                    va=fold==f;pred[va]=expit(((zx[va]-mean)/scale)@result.x+intercept)
                print('PAIRWISE_FIT_COMPLETE',penalty,f,'iterations',result.nit,'gradient',residual,flush=True)
                del differences,train,train_score,pi,ni
            record(prefix+'pair_'+('weak' if penalty==.01 else 'strong'),pred,test_pred,
                dict(method='E31 sampled pairwise logistic ranking stack; L2 shrinkage toward frozen C1 log-loss coefficients',
                    penalty=penalty,inputs=names,fold_models=fitted[:-1],full_model=fitted[-1]))
        best=max(records,key=lambda r:r['oof_auc'])
        candidate=dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary=dict(round=24,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),details=details,names=names,sources=provenance,public_hashes=public_hashes,
            candidates=[candidate],gradient_check_error=float(error),pairs_per_fit=1000000,penalties=[.01,.1],
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on global OOF; frozen log-loss anchors fit on same meta-training partition; not unbiased nested base CV.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('PAIRWISE_BATCH_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    if mode == 22:
        bank = next(inputs.rglob('manifest.csv')).parent
        manifest = pd.read_csv(bank/'manifest.csv').set_index('name')
        public_folds = pd.read_csv(bank/'folds.csv')
        assert np.array_equal(public_folds['id'], arrays['train_id'])
        assert np.array_equal(public_folds['fold'], fold)
        selected = ['ebm_dig', 'ebm_i25_bag4', 'glm_ohk2_bag', 'glm_dl_s50_bag']
        expanded_x, expanded_t = [x], [t]
        external = {}
        for name in selected:
            o, v = np.load(bank/f'oof_{name}.npy'), np.load(bank/f'test_{name}.npy')
            assert o.shape == y.shape and v.shape == arrays['test_id'].shape and np.isfinite(o).all() and np.isfinite(v).all()
            assert abs(roc_auc_score(y, o)-manifest.loc[name,'oof_auc']) < 2e-6
            arrays['external_'+name+'_oof'], arrays['external_'+name+'_test'] = o, v
            expanded_x.append(o[:, None]); expanded_t.append(v[:, None]); names.append('goodpjw2008/'+name)
            external[name] = dict(dataset='goodpjw2008/s6e11-oof-bank', license='CC0', test_kind=str(manifest.loc[name,'test_kind']),
                oof_sha256=hashlib.sha256((bank/f'oof_{name}.npy').read_bytes()).hexdigest(),
                test_sha256=hashlib.sha256((bank/f'test_{name}.npy').read_bytes()).hexdigest(),
                note='GLM/EBM source audited; outer rows excluded from fitting. Public test refits differ in training size; not nested-safe.')
        lm_path = next(inputs.rglob('lm_oof.npy')).parent
        lo, lp = np.load(lm_path/'lm_oof.npy'), np.load(lm_path/'lm_test.npy')
        assert lo.shape == y.shape and lp.shape == arrays['test_id'].shape and np.isfinite(lo).all() and np.isfinite(lp).all()
        arrays['external_megayak_lm_oof'], arrays['external_megayak_lm_test'] = lo, lp
        expanded_x.append(lo[:, None]); expanded_t.append(lp[:, None]); names.append('megayak/target_first_lm')
        external['megayak_lm'] = dict(dataset='megayak/s6e11-target-first-lm', license='CC0',
            oof_sha256=hashlib.sha256((lm_path/'lm_oof.npy').read_bytes()).hexdigest(),test_sha256=hashlib.sha256((lm_path/'lm_test.npy').read_bytes()).hexdigest(),
            note='Published fixed-epoch source excludes scored fold; training environment not independently replayed. Test ranks combine fold and full refits; use ranks, not raw logit/probability assumptions.')
        expanded_x, expanded_t = np.column_stack(expanded_x), np.column_stack(expanded_t)
        for view, ax, at in [('base', x, t), ('expanded', expanded_x, expanded_t)]:
            # Label-free percentile normalization is transductive within each side.
            # Only subsequent standardization and the meta fit use meta-training rows.
            rx = np.column_stack([rankdata(ax[:,j], method='average')/(len(ax)+1) for j in range(ax.shape[1])])
            rt = np.column_stack([rankdata(at[:,j], method='average')/(len(at)+1) for j in range(at.shape[1])])
            zx, zt = logit(np.clip(rx,1e-6,1-1e-6)), logit(np.clip(rt,1e-6,1-1e-6))
            for C in [.01, 1.]:
                pred, models = np.full(len(y),np.nan), []
                for f in range(5):
                    tr, va = fold != f, fold == f
                    scaler = StandardScaler().fit(zx[tr])
                    model = LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx[tr]),y[tr])
                    assert model.n_iter_[0]<200
                    pred[va] = model.predict_proba(scaler.transform(zx[va]))[:,1]
                    models.append(dict(fold=f,fit_rows=int(tr.sum()),coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                        scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist()))
                scaler = StandardScaler().fit(zx)
                model = LogisticRegression(C=C,solver='newton-cholesky',max_iter=200,tol=1e-8).fit(scaler.transform(zx),y)
                assert model.n_iter_[0]<200
                record(prefix+'rank_'+view+('_strong' if C==.01 else '_mild'),pred,model.predict_proba(scaler.transform(zt))[:,1],
                    dict(method='E27/E31 L2 rank-logit stack; research meta CV',C=C,inputs=names[:ax.shape[1]],fold_models=models,
                        full_model=dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist())))
            del rx,rt,zx,zt
        best = max(records,key=lambda r:r['oof_auc'])
        candidate = dict(model=best['run_id'],filename='submission_best.csv',oof_auc=best['oof_auc'],research_only=True,automatic_submission_allowed=False)
        pd.DataFrame(dict(id=arrays['test_id'],is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        np.savez_compressed(out/'predictions.npz',**arrays);pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)
        summary = dict(round=22,status='complete',folds=5,split_seed=42,baseline_oof_auc=float(baseline_auc),names=names,sources=provenance,
            external=external,details=details,public_hashes=public_hashes,candidates=[candidate],versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
            code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
            fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),seconds=time.monotonic()-began,
            limitation='Research meta CV on precomputed public/internal OOF, not nested base CV; label-free transductive ranks; public provenance based on source inspection, not independent retraining.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'candidates.json').write_text(json.dumps([candidate],indent=2))
        print('PUBLIC_ENSEMBLES_COMPLETE',json.dumps([{k:r[k] for k in ['run_id','oof_auc','fold_wins']} for r in records]),flush=True)
        return

    def hill(ids):
        weights, trace = baseline_weights.copy(), []
        score = float(roc_auc_score(y[ids], x[ids] @ weights))
        for step in range(10):
            proposals = []
            for j in range(x.shape[1]):
                w = .9 * weights.copy(); w[j] += .1
                proposals.append((float(roc_auc_score(y[ids], x[ids] @ w)), j, w))
            best, j, w = max(proposals, key=lambda v: v[0])
            if best < score + 1e-6:
                break
            weights, score = w, best
            trace.append(dict(step=step+1, added=names[j], selection_auc=score, weights=weights.tolist()))
        assert np.all(weights >= 0) and np.isclose(weights.sum(), 1)
        return weights, trace

    hill_oof, hill_models = np.full(len(y), np.nan), []
    for f in range(5):
        ids, va = np.flatnonzero(fold != f), fold == f
        w, trace = hill(ids)
        hill_oof[va] = x[va] @ w
        hill_models.append(dict(fold=f, weights=w.tolist(), trace=trace))
        print('ENSEMBLE_META_FOLD_COMPLETE hill', f, flush=True)
    full_w, full_trace = hill(np.arange(len(y)))
    arrays['r21_hill_fit_selection'] = (x @ full_w).astype('float32')
    record('r21_hill', hill_oof, t @ full_w, dict(method='Nonnegative probability hill climb, alpha0.1, max10 steps, gain1e-6',
        fold_models=hill_models, final_weights=full_w.tolist(), final_trace=full_trace,
        full_fit_selection_auc=float(roc_auc_score(y, arrays['r21_hill_fit_selection']))))

    # Equal rank blending gives diverse models a scale-independent comparison.
    rx = np.column_stack([rankdata(x[:, j], method='average') / (len(x)+1) for j in range(x.shape[1])])
    rt = np.column_stack([rankdata(t[:, j], method='average') / (len(t)+1) for j in range(t.shape[1])])
    record('r21_rank', rx.mean(axis=1), rt.mean(axis=1), dict(method='Equal average percentile ranks across eight prediction streams'))
    del rx, rt
    lx, lt = logit(np.clip(x, 1e-6, 1-1e-6)), logit(np.clip(t, 1e-6, 1-1e-6))
    for C in [.01, 1.]:
        pred, models = np.full(len(y), np.nan), []
        for f in range(5):
            tr, va = fold != f, fold == f
            scaler = StandardScaler().fit(lx[tr])
            model = LogisticRegression(C=C, solver='newton-cholesky', max_iter=200, tol=1e-8).fit(scaler.transform(lx[tr]), y[tr])
            assert model.n_iter_[0] < 200
            pred[va] = model.predict_proba(scaler.transform(lx[va]))[:, 1]
            models.append(dict(fold=f, fit_rows=int(tr.sum()), coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
                scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist()))
            print('ENSEMBLE_META_FOLD_COMPLETE stack', C, f, flush=True)
        scaler = StandardScaler().fit(lx)
        model = LogisticRegression(C=C, solver='newton-cholesky', max_iter=200, tol=1e-8).fit(scaler.transform(lx), y)
        assert model.n_iter_[0] < 200
        record('r21_stack_' + ('strong' if C == .01 else 'mild'), pred,
            model.predict_proba(scaler.transform(lt))[:, 1], dict(method='L2 logistic stack on standardized logits', C=C, fold_models=models,
                full_model=dict(coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
                    scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist())))

    best = max(records, key=lambda r: r['oof_auc'])
    filename = 'submission_best.csv'
    pd.DataFrame(dict(id=arrays['test_id'], is_fraud=arrays[best['run_id']+'_test'])).to_csv(out/filename, index=False, float_format='%.10f')
    candidate = dict(model=best['run_id'], filename=filename, oof_auc=best['oof_auc'], research_only=True, automatic_submission_allowed=False)
    summary = dict(round=21, status='complete', folds=5, split_seed=42, feature_release='Existing complete cumulative models; no base refits or feature ablations',
        code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:', 1)[1].encode()).hexdigest(),
        fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(), sources=provenance, public_hashes=public_hashes,
        names=names, correlations=np.corrcoef(x.T).tolist(), details=details, candidates=[candidate],
        baseline_oof_auc=float(baseline_auc), versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        limitation='Globally precomputed OOF base features are not outer-isolated for learned meta-validation. All learned weight/stack CV is research only, not unbiased nested CV. GPT2 used only as published OOF/test predictions, never claimed nested-safe.',
        seconds=time.monotonic()-began)
    np.savez_compressed(out/'predictions.npz', **arrays)
    pd.DataFrame(records).to_csv(out/'experiments.csv', index=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'candidates.json').write_text(json.dumps([candidate], indent=2))
    print('ENSEMBLE_BATCH_COMPLETE', json.dumps(records), flush=True)

def run_column_language_model():
    """Independent class-conditional LM; retain column likelihood evidence for research stacking."""
    import gc,hashlib,json,re,signal,time
    from pathlib import Path
    import importlib.metadata
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import GPT2Model,GPT2TokenizerFast
    from huggingface_hub import hf_hub_download
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from scipy.special import expit,logit

    assert torch.cuda.is_available(),'LM requires CUDA; no local or CPU fallback'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    began=time.monotonic();out=Path('/kaggle/working');smoke=os.environ.get('FRAUD_SMOKE')=='1'
    comp=next(p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'sample_submission.csv').exists())
    source_path=next(Path('/kaggle/input').rglob('credit_card_fraud_2026.csv'))
    read=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False)
    tr,te,source=read(comp/'train.csv'),read(comp/'test.csv'),read(source_path)
    names=[c for c in tr if c not in ['id','is_fraud']];assert len(names)==24
    schema=pd.read_csv(comp/'train.csv',nrows=100);cats=schema[names].select_dtypes('object').columns.tolist()
    nums=[c for c in names if c not in cats];assert len(cats)==5 and len(nums)==19
    bools=[c for c in nums if str(schema[c].dtype)=='bool']
    y=pd.to_numeric(tr.is_fraud).astype('int8').to_numpy();sy=pd.to_numeric(source.is_fraud).astype('int8').to_numpy()
    def normalized(frame):
        values=frame[names].copy()
        for c in nums:values[c]=values[c].map({'False':0.,'True':1.}).astype('float32') if c in bools else values[c].astype('float32')
        return pd.util.hash_pandas_object(values,index=False)
    hs,ht,hv=normalized(source),normalized(tr),normalized(te)
    overlap_train,overlap_test=hs.isin(ht),hs.isin(hv)
    keep=~(overlap_train|overlap_test|hs.duplicated(keep=False))
    source=source.loc[keep].reset_index(drop=True);sy=sy[keep.to_numpy()]
    audit=dict(rows_before=len(hs),rows_retained=len(source),positives_retained=int(sy.sum()),feature_matches_train=int(overlap_train.sum()),feature_matches_test=int(overlap_test.sum()))
    assert audit['feature_matches_train']==audit['feature_matches_test']==0
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    fingerprints={k:digest(p) for k,p in [('train',comp/'train.csv'),('test',comp/'test.csv'),('source',source_path)]}
    assert fingerprints==dict(train='87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5',
        test='10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0',source='4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61')
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y));fold=np.empty(len(y),dtype='int8')
    for f,(_,va) in enumerate(folds):fold[va]=f
    model_repo='distilbert/distilgpt2';revision='2290a62682d06624634c1f46a6ad5be0f47f38aa'
    tok=GPT2TokenizerFast.from_pretrained('openai-community/gpt2',revision='607a30d783dfa663caf39e06633721c8d4cfcd7e')
    # Fixed pretrained numeric vocabulary, plus independent-original categorical tokens.
    # Competition/test labels and validation values never choose the vocabulary.
    vocabulary={i for i in range(len(tok)) if re.fullmatch(r' ?[0-9.,+\-]+',tok.decode([i]))}
    for v in [' False',' True']:vocabulary.update(tok.encode(v,add_special_tokens=False))
    for c in cats:
        for v in source[c].unique():vocabulary.update(tok.encode(' '+v,add_special_tokens=False))
    vocab=np.array(sorted(vocabulary),dtype='int64');V=len(vocab);UNK,END,PAD,FALSE,TRUE,COL0,BOS=V,V+1,V+2,V+3,V+4,V+5,V+29
    NTOK=BOS+1;assert NTOK<32767
    remap=np.full(len(tok),UNK,dtype='int16');remap[vocab]=np.arange(V,dtype='int16')
    all_frame=pd.concat([tr[names],te[names],source[names]],ignore_index=True)
    LMAX=12;tokens=np.full((len(all_frame),24,LMAX),-1,dtype='int16');unknown={}
    for j,c in enumerate(names):
        codes,unique=pd.factorize(all_frame[c],sort=False)
        encoded=tok([' '+v for v in unique],add_special_tokens=False)['input_ids']
        assert max(map(len,encoded))<LMAX,'No truncation permitted: '+c
        table=np.full((len(unique),LMAX),-1,dtype='int16');table[:,0]=COL0+j
        unknown[c]=sum(int(np.any(remap[value]==UNK)) for value in encoded)
        if c in nums:assert unknown[c]==0,'Fixed numeric vocabulary incomplete: '+c
        for k,value in enumerate(encoded):table[k,1:1+len(value)]=remap[value]
        tokens[:,j]=table[codes]
    del all_frame,table,encoded,codes,unique
    gpu_tokens=torch.as_tensor(tokens,device='cuda');del tokens
    ntr,nte=len(tr),len(te);labels=np.r_[y,np.zeros(nte,dtype='int8'),sy]
    gpu_labels=torch.as_tensor(labels,device='cuda')
    params=dict(model_repo=model_repo,revision=revision,tokenizer_revision='607a30d783dfa663caf39e06633721c8d4cfcd7e',
        pretrain_epochs=20,epochs=2,batch_size=64,score_batch_size=64,lr=5e-5,weight_decay=0.,seed=20261111,
        order_training='uniform random permutation per row/batch',score_orders=['schema','reverse_schema'],
        context='BOS, label, column token, unmodified CSV value tokens',column_count=24,max_value_tokens=LMAX-1,
        vocabulary_source='Fixed pretrained numeric token pattern plus independent-original categorical values',
        vocabulary_sha256=hashlib.sha256(vocab.tobytes()).hexdigest(),vocabulary_size=V,unknown_unique_values=unknown,
        inference='Mean per-column True-minus-False log likelihood over two fixed orders; sum plus actual-fit label prior',
        license='Apache-2.0 pretrained model; row-format inspiration megayak CC0 / Chris Deotte target-first method')
    checkpoint=hf_hub_download(model_repo,filename='model.safetensors',revision=revision)
    params['model_file_sha256']=digest(checkpoint)
    assert params['model_file_sha256']=='e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b'
    if os.environ.get('FRAUD_LM_CHECKPOINT_SHA256'):assert params['model_file_sha256']==os.environ['FRAUD_LM_CHECKPOINT_SHA256']
    data=dict(train_id=tr.id.astype('int64').to_numpy(),test_id=te.id.astype('int64').to_numpy(),target=y,fold=fold)
    summary=dict(round=28,status='running',folds=5,split_seed=42,source=audit,fingerprints=fingerprints,
        feature_release='LM raw-spelling complement to complete C2 anchor',field_names=names,lm_config=params,
        code_sha256=hashlib.sha256(Path(__file__).read_text().replace('\r\n','\n').split('\"\"\"Kaggle cumulative modeling:',1)[1].encode()).hexdigest(),
        fold_sha256=hashlib.sha256(fold.tobytes()).hexdigest(),c1_progress={},
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','transformers','scikit-learn']},
        validation='Five outer seed42 folds; fixed epochs; original-only pretraining shared; all scored outer labels excluded from fitting',
        cumulative_feature_note='New raw-text complement; complete909-feature C2 anchor retained in downstream ensemble, not replaced or ablated')
    records=[]
    def persist():
        np.savez_compressed(out/'predictions.tmp.npz',**data);(out/'predictions.tmp.npz').replace(out/'predictions.npz')
        (out/'summary.tmp.json').write_text(json.dumps(summary,indent=2));(out/'summary.tmp.json').replace(out/'summary.json')
        pd.DataFrame(records).to_csv(out/'experiments.csv',index=False)

    def assemble(ids,lab,perm):
        seg=gpu_tokens[ids].long().gather(1,perm[:,:,None].expand(-1,-1,LMAX)).reshape(len(ids),-1)
        valid=seg>=0;T=int(valid.sum(1).max().item())+2
        positions=torch.where(valid,valid.cumsum(1)+1,torch.full_like(seg,T+1))
        buf=torch.full((len(ids),T+2),PAD,dtype=torch.long,device='cuda');buf.scatter_(1,positions,seg.clamp_min(0))
        owner=torch.full_like(buf,-1);field=perm[:,:,None].expand(-1,-1,LMAX).reshape(len(ids),-1)
        owner.scatter_(1,positions,field);buf[:,0]=BOS;buf[:,1]=FALSE+lab
        cur,nxt=buf[:,:T],buf[:,1:T+1];owner=owner[:,:T]
        target=torch.where(nxt<=END,nxt,torch.full_like(nxt,END));target=torch.where(owner>=0,target,torch.full_like(target,-100))
        assert int((target==END).sum())==len(ids)*24
        return cur.contiguous(),target.contiguous(),owner.contiguous()

    class CompactLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.body=GPT2Model.from_pretrained(model_repo,revision=revision,attn_implementation='sdpa')
            old=self.body.wte.weight.detach().clone();embedding=nn.Embedding(NTOK,old.shape[1])
            with torch.no_grad():
                embedding.weight[:V].copy_(old[torch.from_numpy(vocab)])
                embedding.weight[UNK].copy_(old.mean(0));embedding.weight[END].copy_(old[tok.encode(',')[0]])
                embedding.weight[PAD].copy_(old.mean(0));embedding.weight[BOS].copy_(old[50256])
                for lab,text in [(FALSE,' False'),(TRUE,' True')]:embedding.weight[lab].copy_(old[tok.encode(text)[0]])
                for j,c in enumerate(names):embedding.weight[COL0+j].copy_(old[tok.encode(' '+c)].mean(0))
            self.body.set_input_embeddings(embedding);self.body.config.vocab_size=NTOK
            self.body.config.pad_token_id=PAD;del old
        def forward(self,inp,exact=False):
            h=self.body(inp,attention_mask=(inp!=PAD).long(),use_cache=False).last_hidden_state
            if exact:
                with torch.autocast('cuda',enabled=False):return F.linear(h.float(),self.body.wte.weight[:END+1].float())
            return F.linear(h,self.body.wte.weight[:END+1])

    def train_model(model,rows,epochs,seed,max_steps=None):
        model.train();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        optimizer=torch.optim.AdamW(model.parameters(),lr=params['lr'],weight_decay=0.,fused=True)
        scaler=torch.amp.GradScaler('cuda');rows_t=torch.as_tensor(rows,device='cuda');steps=0;seen=0;start=time.monotonic()
        for ep in range(epochs):
            order=rows_t[torch.randperm(len(rows_t),device='cuda')]
            for start_row in range(0,len(rows_t),params['batch_size']):
                idx=order[start_row:start_row+params['batch_size']];lab=gpu_labels[idx].long()
                perm=torch.rand(len(idx),24,device='cuda').argsort(1);inp,tgt,_=assemble(idx,lab,perm)
                optimizer.zero_grad(set_to_none=True)
                progress=(ep*len(rows_t)+start_row)/(epochs*len(rows_t))
                for group in optimizer.param_groups:group['lr']=params['lr']*(1-progress)
                with torch.autocast('cuda',dtype=torch.float16):loss=F.cross_entropy(model(inp).flatten(0,1),tgt.flatten(),ignore_index=-100)
                assert torch.isfinite(loss)
                scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer);scaler.update();steps+=1;seen+=len(idx)
                if max_steps and steps>=max_steps:
                    torch.cuda.synchronize();return dict(seconds=time.monotonic()-start,rows=seen,steps=steps)
            print('LM_EPOCH_COMPLETE',ep+1,'rows',len(rows),'seconds',time.monotonic()-start,flush=True)
        torch.cuda.synchronize();return dict(seconds=time.monotonic()-start,rows=seen,steps=steps,epochs=epochs,fit_rows=len(rows))

    def score(model,rows):
        model.eval();result=np.zeros((len(rows),24),dtype='float64')
        with torch.inference_mode():
            for order_id in range(2):
                for start in range(0,len(rows),params['score_batch_size']):
                    batch=rows[start:start+params['score_batch_size']];idx=torch.as_tensor(batch,device='cuda');B=len(batch)
                    perm=torch.arange(24,device='cuda') if order_id==0 else torch.arange(23,-1,-1,device='cuda')
                    perm=perm[None,:].expand(B,-1)
                    inp,tgt,owner=assemble(idx,torch.zeros(B,dtype=torch.long,device='cuda'),perm)
                    both=torch.cat([inp,inp]);both[B:,1]=TRUE
                    with torch.autocast('cuda',dtype=torch.float16):lg=model(both,exact=True)
                    loss=F.cross_entropy(lg.flatten(0,1),tgt.repeat(2,1).flatten(),ignore_index=-100,reduction='none').view(2*B,-1)
                    per=torch.zeros((2*B,24),device='cuda');per.scatter_add_(1,owner.repeat(2,1).clamp_min(0),loss)
                    llr=(per[:B]-per[B:]).cpu().numpy();assert np.isfinite(llr).all()
                    result[start:start+B]+=llr/2
        return result.astype('float32')

    # A pure batching check proves that each field contributes exactly once, including END.
    check_ids=torch.tensor([0,1],device='cuda');check_perm=torch.arange(24,device='cuda')[None,:].expand(2,-1)
    ci,ct,co=assemble(check_ids,torch.zeros(2,dtype=torch.long,device='cuda'),check_perm)
    expected=(gpu_tokens[check_ids]>=0).sum((1,2));assert torch.equal((ct>=0).sum(1),expected)
    assert torch.all((co>=0).sum(1)==expected)
    print('LM_BATCHING_CHECK_PASSED',json.dumps(dict(vocabulary=V,unknown=unknown,source=audit)),flush=True)
    if smoke:
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('LM probe budget')));signal.alarm(1800)
        model=CompactLM().cuda();assert next(model.parameters()).is_cuda
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        meta=train_model(model,folds[0][0],1,params['seed'],max_steps=128)
        started=time.monotonic();q=score(model,folds[0][1][:2048]);torch.cuda.synchronize();score_seconds=time.monotonic()-started
        rps=meta['rows']/meta['seconds'];training_projection=(len(source)*params['pretrain_epochs']+5*len(folds[0][0])*params['epochs'])/rps
        scoring_projection=5*(len(folds[0][1])+nte)*score_seconds/2048
        summary.update(status='smoke_complete',resource_probe=dict(cuda_verified=True,train_rows=meta['rows'],train_seconds=meta['seconds'],
            score_rows=2048,score_seconds=score_seconds,score_orders=2,column_count=24,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,training_seconds_projection=training_projection,
            scoring_seconds_projection=scoring_projection,total_seconds_projection=training_projection+scoring_projection,
            batching_checks_passed=True,model_file_sha256=params['model_file_sha256'],note='Resource/interface probe only; no sampled AUC'))
        persist();print('COLUMN_LM_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True);return

    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('LM bounded session')));signal.alarm(31500)
    progress={};resume=os.environ.get('FRAUD_RESUME_DIR')
    if resume:
        old=json.loads((Path(resume)/'summary.json').read_text())
        for key in ['code_sha256','fingerprints','fold_sha256','lm_config']:assert old[key]==summary[key],'LM resume mismatch: '+key
        data.update(dict(np.load(Path(resume)/'predictions.npz',allow_pickle=False)));progress=old['c1_progress']
        summary['original_pretraining']=old.get('original_pretraining')
    summary['c1_progress']=progress
    try:
        replica_path=Path(resume)/'lm_replica.pt' if resume else out/'lm_replica.pt'
        if replica_path.exists():
            if resume:assert digest(replica_path)==old['replica_state_sha256']
            replica=torch.load(replica_path,map_location='cpu',weights_only=True)
        else:
            model=CompactLM().cuda();original_rows=np.arange(ntr+nte,len(labels))
            assert len(original_rows)==len(source)
            meta=train_model(model,original_rows,params['pretrain_epochs'],params['seed'])
            replica={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(replica,out/'lm_replica.pt')
            summary['original_pretraining']=meta;del model;gc.collect();torch.cuda.empty_cache()
        if resume:torch.save(replica,out/'lm_replica.pt')
        summary['replica_state_sha256']=digest(out/'lm_replica.pt');persist()
        for f,(fit,va) in enumerate(folds):
            if str(f) in progress:continue
            assert np.all(fold[fit]!=f) and len(fit)==559968
            started=time.monotonic();model=CompactLM().cuda();model.load_state_dict(replica)
            meta=train_model(model,fit,params['epochs'],params['seed']+f)
            prior=float(y[fit].mean())
            for kind,rows in [('foldval',va),('foldtest',np.arange(ntr,ntr+nte))]:
                fields=score(model,rows)
                data[f'r28_distillm_{kind}_f{f}']=expit(fields.astype('float64').sum(1)+logit(prior)).astype('float32')
                for j in range(24):data[f'lm_field_{j:02d}_{kind}_f{f}']=fields[:,j]
            progress[str(f)]=dict(fit_rows=len(fit),epochs=params['epochs'],prior=prior,device='cuda:0',train=meta,
                outer_auc=float(roc_auc_score(y[va],data[f'r28_distillm_foldval_f{f}'])),seconds=time.monotonic()-started,
                field_count=24,score_orders=2,original_only_pretraining=True)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            del model;gc.collect();torch.cuda.empty_cache()
        for stem in ['r28_distillm']+[f'lm_field_{j:02d}' for j in range(24)]:
            oof=np.empty(ntr,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=data[f'{stem}_foldval_f{f}']
            data[stem+'_oof']=oof;data[stem+'_test']=np.mean([data[f'{stem}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
        name='r28_distillm';auc=float(roc_auc_score(y,data[name+'_oof']))
        records.append(dict(run_id=name,status='complete',hypothesis='E29 independent DistilGPT2 with retained column likelihood evidence',config=json.dumps(params),
            split_seed=42,oof_auc=auc,fold_auc=json.dumps([progress[str(f)]['outer_auc'] for f in range(5)]),prediction_keys=name+'_oof,'+name+'_test',execution='Kaggle GPU'))
        candidate=dict(model=name,filename='submission_best.csv',oof_auc=auc,research_only=True)
        pd.DataFrame(dict(id=data['test_id'],is_fraud=data[name+'_test'])).to_csv(out/'submission_best.csv',index=False,float_format='%.10f')
        summary.update(status='complete',candidates=[candidate],seconds=time.monotonic()-began);persist()
        (out/'candidates.json').write_text(json.dumps([candidate],indent=2));print('COLUMN_LM_COMPLETE',auc,flush=True)
    except Exception as error:
        summary.update(status='partial',error=repr(error));persist();raise

if os.environ.get('FRAUD_LOCAL_ZONES') == '1':
    evaluate_low_risk_zones()
    raise SystemExit(0)

if os.environ.get('FRAUD_LOCAL_SOFT_RANK') == '1':
    evaluate_soft_rank_stack()
    raise SystemExit(0)

if os.environ.get('FRAUD_ROUND')=='45':
    run_secondary_meta_validation()
    raise SystemExit(0)
if os.environ.get('FRAUD_ROUND')=='43':
    audit_numeric_token_partitions()
    raise SystemExit(0)
if os.environ.get('FRAUD_ROUND')=='41':
    run_inference_policy_diagnostic()
    raise SystemExit(0)
if os.environ.get('FRAUD_ROUND')=='28':
    run_column_language_model()
    raise SystemExit(0)
if os.environ.get('FRAUD_ROUND')=='49':
    run_categorical_tan()
    raise SystemExit(0)

if os.environ.get('FRAUD_ROUND') in ('21', '22', '24', '25', '26', '29', '30', '32', '34', '36', '37', '39', '42', '47', '50', '51', '59'):
    run_saved_prediction_ensembles()
    raise SystemExit(0)

import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
from itertools import combinations
import signal
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from scipy.special import expit, logit
import lightgbm as lgb
from catboost import CatBoostClassifier
import torch
from torch import nn
from xgboost import XGBClassifier

START = time.monotonic()
ROUND = int(os.environ.get('FRAUD_ROUND', '7'))
assert ROUND in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63)
PREFIX = f'r{ROUND}_'
SPLIT_SEED = int(os.environ.get('FRAUD_SPLIT_SEED', '42' if ROUND >= 10 else '20261104'))
ENCODING_SEED, STOP_SEED, MODEL_SEED = 20261104, 20261104, 20261103
OUT = Path('/kaggle/working')
COMP = next(p.parent for p in Path('/kaggle/input').rglob('train.csv')
            if (p.parent / 'sample_submission.csv').exists())
SOURCE = next(Path('/kaggle/input').rglob('credit_card_fraud_2026.csv'))
gpu = (subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                      capture_output=True, text=True, check=True).stdout.strip()
       if ROUND in (5, 8, 11, 12, 13, 14, 15, 16, 17, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 61) else 'Kaggle CPU')
print('GPU', gpu, flush=True)
train, test = pd.read_csv(COMP / 'train.csv'), pd.read_csv(COMP / 'test.csv')
original, sample = pd.read_csv(SOURCE), pd.read_csv(COMP / 'sample_submission.csv')
assert train.id.is_unique and test.id.is_unique
assert sample.columns.tolist() == ['id', 'is_fraud']
assert np.array_equal(test.id, sample.id)
assert not set(train.id).intersection(test.id)
assert set(train.is_fraud.unique()) == {0, 1}
features = train.drop(columns=['id', 'is_fraud']).columns.tolist()
assert set(original.columns) - {'transaction_id', 'is_fraud'} == set(features)
X, T, S = train[features].copy(), test[features].copy(), original[features].copy()
y, sy = train.is_fraud.to_numpy(dtype=np.int8), original.is_fraud.to_numpy(dtype=np.int8)
cats = X.select_dtypes(include=['object', 'category']).columns.tolist()
nums = [c for c in features if c not in cats]
for frame in (X, T, S):
    for c in cats:
        frame[c] = frame[c].fillna('__MISSING__').astype(str)
    for c in nums:
        frame[c] = frame[c].astype('float32')
    assert not frame.isna().any().any(), 'Review unexpected missing values before fitting'
    assert np.isfinite(frame[nums].to_numpy()).all()

# Hash normalized feature values only. No source copy of any competition row may train a model.
h_train = pd.util.hash_pandas_object(X, index=False)
h_test = pd.util.hash_pandas_object(T, index=False)
h_source = pd.util.hash_pandas_object(S, index=False)
overlap_train, overlap_test = h_source.isin(h_train), h_source.isin(h_test)
source_duplicates = h_source.duplicated(keep=False)
keep = ~(overlap_train | overlap_test | source_duplicates)
source_audit = {
    'version': 5, 'rows_before': len(S), 'positives_before': int(sy.sum()),
    'feature_matches_train': int(overlap_train.sum()), 'feature_matches_test': int(overlap_test.sum()),
    'duplicate_source_rows_removed': int(source_duplicates.sum()),
    'rows_retained': int(keep.sum()), 'positives_retained': int(sy[keep.to_numpy()].sum()),
}
# Report conflicts for matching train examples without ever using their labels as source data.
train_labels = dict(zip(h_train.to_numpy(), y))
source_audit['overlapping_label_conflicts'] = sum(
    int(label) != int(train_labels[h]) for h, label in zip(h_source, sy) if h in train_labels)
S, sy = S.loc[keep].reset_index(drop=True), sy[keep.to_numpy()]
assert len(S) > 0 and set(np.unique(sy)) == {0, 1}
print('SOURCE_AUDIT', json.dumps(source_audit), flush=True)

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

fingerprints = {name: digest(path) for name, path in
                [('train', COMP / 'train.csv'), ('test', COMP / 'test.csv'), ('source', SOURCE)]}
assert fingerprints['source'] == '4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61'
versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost', 'torch', 'lightgbm']}
if ROUND in (5, 8):
    assert torch.cuda.is_available(), 'Neural training requires CUDA; no CPU fallback'
torch.set_num_threads(2 if ROUND in (5, 8, 11) else 4)
if ROUND == 8:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                    'tabm==0.0.3', 'rtdl-num-embeddings==0.0.12'], check=True, timeout=180)
    from tabm import TabM
    versions['tabm'] = importlib.metadata.version('tabm')
folds = list(StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED).split(X, y))
fold_id = np.full(len(y), -1, dtype=np.int8)
for f, (_, va) in enumerate(folds):
    fold_id[va] = f
assert np.all(fold_id >= 0)
summary = {'round': ROUND, 'code_sha256': hashlib.sha256(Path(__file__).read_text().split('\"\"\"Kaggle cumulative modeling:', 1)[1].encode()).hexdigest(),
           'fold_sha256': hashlib.sha256(fold_id.tobytes()).hexdigest(),
           'encoding_seed': ENCODING_SEED, 'stopping_seed': STOP_SEED, 'source': source_audit, 'fingerprints': fingerprints,
           'versions': versions, 'gpu': gpu, 'split_seed': SPLIT_SEED, 'folds': 5,
           'validation': 'Outer stratified 5-fold; inner holdout stopping then full outer-training refit',
           'selection_note': 'All model families receive the same cumulative features; no feature-pack ablations.',
           'positive_counts_by_fold': [int(y[va].sum()) for _, va in folds]}
predictions = {'train_id': train.id.to_numpy(), 'test_id': test.id.to_numpy(), 'target': y, 'fold': fold_id}
records = []

def persist():
    np.savez_compressed(OUT / 'predictions.tmp.npz', **predictions)
    (OUT / 'predictions.tmp.npz').replace(OUT / 'predictions.npz')
    pd.DataFrame(records).to_csv(OUT / 'experiments.csv', index=False)
    (OUT / 'summary.tmp.json').write_text(json.dumps(summary, indent=2, default=str))
    (OUT / 'summary.tmp.json').replace(OUT / 'summary.json')

def timeout_handler(*_):
    raise TimeoutError('Round reached its bounded compute limit; completed folds are checkpointed')

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm((5400 if os.environ.get('FRAUD_SMOKE') == '1' else 42500) if ROUND==61 else (2400 if os.environ.get('FRAUD_SMOKE') == '1' else 13500) if ROUND in (33,38,44,48,52,53,54,55,57,58, 60, 61, 62, 63) else (1200 if os.environ.get('FRAUD_SMOKE') == '1' else 3600) if ROUND==56 else 1800 if ROUND == 31 and os.environ.get('FRAUD_SMOKE') == '1' else 6900 if ROUND >= 10 else 3600)

if ROUND == 19:
    # Domain membership diagnostic only. Fraud labels and IDs never enter fit.
    signal.alarm(600)
    train_indices = X.sample(n=50000, random_state=MODEL_SEED).index.to_numpy()
    test_indices = T.sample(n=50000, random_state=MODEL_SEED + 1).index.to_numpy()
    domain = pd.concat([X.iloc[train_indices], T.iloc[test_indices]], ignore_index=True)
    assert domain.columns.tolist() == features and not {'id', 'is_fraud'}.intersection(features)
    membership = np.r_[np.zeros(50000), np.ones(50000)].astype('int8')
    domain_folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(domain, membership))
    domain_fold_id = np.full(len(domain), -1, dtype='int8')
    domain_oof = np.full(len(domain), np.nan, dtype='float32')
    params = dict(n_estimators=300, num_leaves=7, max_depth=3, learning_rate=.05,
        min_child_samples=200, reg_lambda=10, subsample=.8, subsample_freq=1,
        colsample_bytree=1., n_jobs=2, verbosity=-1, random_state=MODEL_SEED)
    importance = np.zeros(len(features))
    fold_scores = []
    for f, (tr, va) in enumerate(domain_folds):
        a, b = domain.iloc[tr].copy(), domain.iloc[va].copy()
        for c in cats:
            levels = sorted(a[c].unique())
            a[c] = pd.Categorical(a[c], categories=levels)
            b[c] = pd.Categorical(b[c], categories=levels)
        classifier = lgb.LGBMClassifier(**params)
        classifier.fit(a, membership[tr], categorical_feature=cats)
        domain_oof[va] = classifier.predict_proba(b)[:, 1]
        domain_fold_id[va] = f
        importance += classifier.feature_importances_ / 5
        score = float(roc_auc_score(membership[va], domain_oof[va]))
        fold_scores.append(score)
        print('DOMAIN_FOLD_COMPLETE', f, score, flush=True)
    assert np.isfinite(domain_oof).all() and np.all(domain_fold_id >= 0)
    auc = float(roc_auc_score(membership, domain_oof))
    predictions = dict(sample_id=np.r_[train.id.to_numpy()[train_indices], test.id.to_numpy()[test_indices]],
        domain_target=membership, domain_fold=domain_fold_id, r19_domain_oof=domain_oof)
    summary.update(status='complete', prediction_kind='domain_shift_diagnostic_not_fraud',
        validation='Five-fold stratified dataset-membership CV; no fraud targets in fitting or sampling',
        domain_auc=auc, domain_fold_auc=fold_scores, domain_rows=len(domain),
        domain_features=features, excluded_features=['id', 'is_fraud'], domain_params=params,
        strong_shift_detected=bool(auc >= .55 and sum(s > .53 for s in fold_scores) >= 4),
        domain_feature_importance=dict(zip(features, importance.tolist())),
        sampling_seeds=[MODEL_SEED, MODEL_SEED + 1], split_seed=42,
        execution='Kaggle CPU', training_seconds=time.monotonic() - START)
    records = [dict(run_id='r19_domain', status='complete',
        hypothesis='E23 raw-feature train-versus-test membership diagnostic',
        metric='Dataset membership ROC AUC, not fraud ROC AUC', membership_auc=auc,
        fold_auc=json.dumps(fold_scores), cv='stratified-5fold-domain-membership',
        config=json.dumps(params), prediction_keys='r19_domain_oof', execution='Kaggle CPU')]
    persist()
    signal.alarm(0)
    print('DOMAIN_DIAGNOSTIC_COMPLETE', auc, flush=True)
    raise SystemExit(0)

# Independent source-only representations never access competition targets.
source_continuous = [c for c in nums if S[c].nunique() > 12]
source_scaler = StandardScaler().fit(S[source_continuous])
source_z = source_scaler.transform(S[source_continuous]).astype('float32')
source_pca = PCA(n_components=min(6, len(source_continuous)), random_state=20261104).fit(source_z)
source_pca_replay = None
if ROUND in (58, 60, 62, 63):
    expected = os.environ['FRAUD_E58_ARCHIVE_SHA256']
    parent_files = (q for q in Path('/kaggle/input').rglob('predictions.npz')
                    if q.with_name('summary.json').exists())
    pca_parent_path = next(q for q in parent_files if digest(q) == expected)
    parent_summary = json.loads(pca_parent_path.with_name('summary.json').read_text())
    assert parent_summary['fingerprints'] == fingerprints and parent_summary['split_seed'] == SPLIT_SEED
    pca_names = [f'source_pca_{j}' for j in range(source_pca.n_components_)]

    def pca_inputs(frame):
        z = source_scaler.transform(frame[source_continuous]).astype('float32')
        return np.column_stack((np.ones(len(z)), z))

    with np.load(pca_parent_path, allow_pickle=False) as archived:
        for key in ('train_id', 'test_id', 'fold'):
            assert np.array_equal(archived[key], predictions[key]), key

        def archived_pca(fold, partition):
            key = f'r53_state_f{fold}_'
            columns = parent_summary['c1_progress'][str(fold)]['state_schema']['design_numeric']
            index = [columns.index(name) for name in pca_names]
            design = archived[f'r53_audit_f{fold}_{partition}_excess_risk_map0'].reshape(32, 1535)
            mean = archived[key+'design_mean'][index]
            scale = archived[key+'design_scale'][index]
            return design[:, index], mean, scale

        # Recover rounding-sensitive PCA axes from saved feature values on 32
        # unlabeled anchors. Validate the affine map on 160 disjoint rows.
        test_anchors = []
        for f in range(5):
            a, mean, scale = archived_pca(f, 'foldtest')
            u = a * scale + mean
            test_anchors.append(np.sign(u) * np.expm1(np.abs(u)))
        source_pca_replay, _, rank, _ = np.linalg.lstsq(pca_inputs(T.iloc[:32]),
                                                       np.mean(test_anchors, axis=0), rcond=None)
        assert rank == len(source_continuous)+1
        axis_error = float(np.max(np.abs(source_pca_replay[1:] - source_pca.components_.T)))
        assert axis_error <= 5e-4, ('Archived E58 basis drift', axis_error)
        replay_error = 0.
        for f, (_, va) in enumerate(folds):
            a, mean, scale = archived_pca(f, 'foldval')
            p = (pca_inputs(X.iloc[va[:32]]) @ source_pca_replay).astype('float32')
            restored = (np.sign(p) * np.log1p(np.abs(p)) - mean) / scale
            replay_error = max(replay_error, float(np.max(np.abs(restored - a))))
        assert replay_error <= 2e-6, ('Archived E58 PCA feature replay', replay_error)
        summary['source_pca_replay'] = dict(anchor_rows=32, heldout_rows=160,
            input_columns=source_continuous, archived_axis_error=axis_error, maximum_standardized_error=replay_error)
        print('E64_SOURCE_PCA_REPLAY', json.dumps(summary['source_pca_replay']), flush=True)
source_tree = cKDTree(source_z)
source_support = {c: np.sort(S[c].unique()).astype('float64') for c in source_continuous}

FLAGS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']

def engineer(frame, pack):
    packs = [pack] if isinstance(pack, str) else pack
    frame = frame.copy()
    if 'source_geometry' in packs:
        z = source_scaler.transform(frame[source_continuous]).astype('float32')
        if source_pca_replay is None:
            projected = source_pca.transform(z)
        else:
            projected = z @ source_pca_replay[1:] + source_pca_replay[0]
        for j in range(projected.shape[1]):
            frame['source_pca_' + str(j)] = projected[:, j].astype('float32')
        # Soft rates from 16 independent original examples, not presumed ground truth.
        near_rate, near_distance = [], []
        for start in range(0, len(frame), 50000):
            distance, index = source_tree.query(z[start:start + 50000], k=16, workers=2)
            near_rate.append(sy[index].mean(axis=1))
            near_distance.append(distance.mean(axis=1))
        frame['source_knn_rate16'] = np.concatenate(near_rate).astype('float32')
        frame['source_knn_distance16'] = np.concatenate(near_distance).astype('float32')
        for c, values in source_support.items():
            raw = frame[c].to_numpy(dtype='float64')
            right = np.searchsorted(values, raw).clip(0, len(values) - 1)
            left = (right - 1).clip(0, len(values) - 1)
            snap = np.where(abs(raw - values[left]) <= abs(raw - values[right]), values[left], values[right])
            frame[c + '_source_snap'] = snap.astype('float32')
            frame[c + '_source_residual'] = (raw - snap).astype('float32')
            frame[c + '_source_abs_residual'] = abs(raw - snap).astype('float32')
    if 'value_encoding' in packs:
        frame = frame.copy()  # Compact the source feature blocks before extending the matrix.
        # Full prefixes retain more information than isolated decimal digits.
        for c in source_continuous:
            units = np.rint(frame[c].to_numpy(dtype='float64') * 100).astype('int64')
            integer = units // 100
            length = np.floor(np.log10(np.maximum(integer, 1))).astype('int64') + 1
            divisor = np.power(10.0, np.maximum(length - 2, 0))
            values = {'integer': integer, 'tens': units // 1000, 'tenths_prefix': units // 10,
                      'cents_pair': units % 100, 'leading1': length * 10 + integer // np.power(10, length - 1),
                      'leading2': length * 100 + np.floor(integer / divisor).astype('int64')}
            for key, value in values.items():
                frame['digitkey_' + c + '_' + key] = value.astype('float32')
        frame = frame.copy()
    if 'activity' in packs:
        frame['activity_ratio'] = frame.txn_count_last_24h / (frame.hours_since_last_txn + 1)
        frame['log_hours'] = np.log1p(frame.hours_since_last_txn)
        frame['log_txn_count'] = np.log1p(frame.txn_count_last_24h)
    if 'amount' in packs:
        frame['amount_balance'] = frame.amount_usd / (frame.account_balance_usd + 1)
        frame['log_amount'] = np.log1p(frame.amount_usd)
        frame['log_balance'] = np.log1p(frame.account_balance_usd)
    if 'authentication' in packs:
        frame['flag_count'] = frame[FLAGS].sum(axis=1)
        frame['auth_channel'] = frame.auth_method + '|' + frame.channel
        frame['auth_ip_mismatch'] = frame.auth_method + '|' + frame.ip_country_mismatch.astype(str)
    if 'pairs' in packs:
        for left, right in combinations(cats, 2):
            frame['pair_' + left + '_' + right] = frame[left] + '|' + frame[right]
    if 'digits' in packs:
        for c in ['amount_usd', 'account_balance_usd', 'hours_since_last_txn', 'distance_from_home_km']:
            cents = np.rint(frame[c].astype('float64') * 100).astype('int64')
            frame[c + '_hundredths_digit'] = (cents % 10).astype('float32')
            frame[c + '_tenths_digit'] = ((cents // 10) % 10).astype('float32')
            frame[c + '_units_digit'] = ((cents // 100) % 10).astype('float32')
    if 'bins' in packs:
        for c, width in [('amount_usd', 10), ('amount_usd', 50), ('account_balance_usd', 500),
                         ('hours_since_last_txn', 2), ('distance_from_home_km', 5),
                         ('velocity_score', 10), ('merchant_risk_score', 10)]:
            frame[c + '_bin_' + str(width)] = np.floor(frame[c] / width).astype('int32').astype(str)
    return frame


def category_keys(frame):
    keys = frame[cats].copy()
    for left, right in combinations(cats, 2):
        keys['pair_' + left + '_' + right] = frame[left] + '|' + frame[right]
    return keys


def value_keys(frame):
    columns = nums + [c for c in frame if c.startswith('digitkey_')]
    return frame[columns].astype(str)


def fit_smooth_block_logistic(base, extra, labels, initial_coefficient,
                              initial_intercept, l2_multiplier, backend='cupy', sample_weight=None,
                              initial_extra=None):
    """Joint E39 convex fit; unchanged C2 elastic penalty, new-block L2 only.

    Split old coefficients into nonnegative parts so L-BFGS-B can optimize
    the exact L1 objective. The measured CPU path uses the same objective.
    """
    from scipy.optimize import minimize
    assert backend in ('numpy', 'cupy', 'cpu') and l2_multiplier in (1., 10.)
    assert base.ndim == extra.ndim == 2 and len(base) == len(extra) == len(labels)
    assert len(labels) > 0 and np.array_equal(np.unique(labels), [0, 1])
    assert np.isfinite(base).all() and np.isfinite(extra).all()
    n, old_width = base.shape
    new_width = extra.shape[1]
    assert old_width > 0 and 0 < new_width <= 512 and old_width + new_width <= 1536
    initial_coefficient = np.asarray(initial_coefficient, dtype='float64')
    assert initial_coefficient.shape == (old_width,) and np.isfinite(initial_coefficient).all()
    assert np.isfinite(initial_intercept)
    row_weight = np.ones(n, dtype='float64') if sample_weight is None else np.asarray(sample_weight, dtype='float64').copy()
    assert row_weight.shape == (n,) and np.isfinite(row_weight).all() and np.all(row_weight > 0)
    row_weight /= row_weight.mean()
    if backend == 'cupy':
        import cupy as xp
        free, total = xp.cuda.runtime.memGetInfo()
        required = 8 * (base.size + extra.size + 5 * n)
        assert required * 1.3 < free - .2 * total, 'Joint E39 float64 memory guard'
        host = xp.asnumpy
    else:
        if backend == 'numpy':
            assert n <= 3000 and old_width + new_width <= 64, 'Tiny numerical CPU check only'
        else:
            cgroup = Path('/sys/fs/cgroup')
            available = int((cgroup/'memory.max').read_text()) - int((cgroup/'memory.current').read_text())
            assert 1.3 * 8 * (base.size + extra.size + 5*n) < available, 'CPU float64 matrix memory guard'
        xp, host = np, np.asarray
    started = time.monotonic()
    # Transfer original arrays before casting on device: avoid full float64
    # host conversions plus pinned staging copies of the same design matrix.
    a = xp.asarray(base).astype(xp.float64, copy=False)
    b = xp.asarray(extra).astype(xp.float64, copy=False)
    target = xp.asarray(labels, dtype=xp.float64)
    loss_weight = xp.asarray(row_weight, dtype=xp.float64)
    l1 = .5 / (.02 * n)
    old_l2, new_l2 = l1, l2_multiplier * l1
    extra_start = np.zeros(new_width) if initial_extra is None else np.asarray(initial_extra, dtype=np.float64)
    assert extra_start.shape == (new_width,) and np.isfinite(extra_start).all()
    theta0 = np.r_[np.maximum(initial_coefficient, 0),
        np.maximum(-initial_coefficient, 0), extra_start, initial_intercept]

    def evaluate(theta, certificate=False):
        t = xp.asarray(theta, dtype=xp.float64)
        w, v = t[:old_width] - t[old_width:2 * old_width], t[2 * old_width:-1]
        z = a @ w + b @ v + t[-1]
        residual = loss_weight * (1 / (1 + xp.exp(-xp.clip(z, -700, 700))) - target)
        g, h = a.T @ residual / n + old_l2 * w, b.T @ residual / n + new_l2 * v
        intercept_gradient = residual.mean()
        objective = xp.mean(loss_weight * (xp.logaddexp(0., z) - target * z))
        objective += .5 * old_l2 * xp.dot(w, w) + .5 * new_l2 * xp.dot(v, v)
        objective += l1 * t[:2 * old_width].sum()
        if certificate:
            projected = xp.where(w != 0, xp.abs(g + l1 * xp.sign(w)),
                xp.maximum(xp.abs(g) - l1, 0))
            kkt = max(float(host(xp.max(projected))), float(host(xp.max(xp.abs(h)))),
                abs(float(host(intercept_gradient))))
            return float(host(objective)), kkt
        gradient = xp.concatenate([g + l1, -g + l1, h,
            xp.reshape(intercept_gradient, (1,))])
        return float(host(objective)), host(gradient)

    initial_objective, _ = evaluate(theta0)
    result = minimize(evaluate, theta0, jac=True, method='L-BFGS-B',
        bounds=[(0., None)] * (2 * old_width) + [(None, None)] * (new_width + 1),
        options=dict(maxiter=4000, maxfun=10000, maxls=50, maxcor=20,
            gtol=1e-8, ftol=1e-14))
    objective, kkt = evaluate(result.x, certificate=True)
    optimizer_retries = []
    for retry_ftol in (1e-16, 0.):
        if result.success and kkt < 1e-5:
            break
        print('JOINT_OPTIMIZER_RETRY', json.dumps(dict(kkt=kkt, objective=objective, ftol=retry_ftol)), flush=True)
        # Restart the identical convex objective with fresh curvature history.
        # Canonical split coordinates avoid cancellation of positive/negative parts.
        previous = result.x.copy()
        old_weight = previous[:old_width] - previous[old_width:2*old_width]
        previous[:old_width] = np.maximum(old_weight, 0)
        previous[old_width:2*old_width] = np.maximum(-old_weight, 0)
        result = minimize(evaluate, previous, jac=True, method='L-BFGS-B',
            bounds=[(0., None)] * (2 * old_width) + [(None, None)] * (new_width + 1),
            options=dict(maxiter=4000, maxfun=10000, maxls=100, maxcor=30,
                gtol=1e-10, ftol=retry_ftol))
        objective, kkt = evaluate(result.x, certificate=True)
        optimizer_retries.append(dict(ftol=retry_ftol, iterations=int(result.nit),
            evaluations=int(result.nfev), max_kkt_residual=kkt, objective=objective,
            message=str(result.message)))
    assert result.success and kkt < 1e-5, ('Joint E39 convergence failed', result.message, kkt)
    assert np.isfinite(result.x).all() and objective <= initial_objective + 1e-12
    coefficient = np.r_[result.x[:old_width] - result.x[old_width:2 * old_width],
        result.x[2 * old_width:-1]]
    metadata = dict(rows=n, old_columns=old_width, new_columns=new_width,
        backend=backend, old_C=.02, old_l1_ratio=.5, new_l2_multiplier=l2_multiplier,
        old_l1=l1, old_l2=old_l2, new_l2=new_l2,
        initial_objective=initial_objective, final_objective=objective,
        max_kkt_residual=kkt, iterations=int(result.nit), evaluations=int(result.nfev),
        solver_message=str(result.message), seconds=time.monotonic() - started,
        optimizer_retries=optimizer_retries,
        objective='Mean logistic loss + old C2 elastic penalty + separate new-block L2; unpenalized intercept')
    metadata.update(weighted=sample_weight is not None, weight_sum=float(row_weight.sum()),
        effective_sample_size=float(row_weight.sum()**2 / np.dot(row_weight, row_weight)),
        class_weight_sums=[float(row_weight[labels == c].sum()) for c in (0, 1)])
    # SciPy callback cycles can outlive this call; release their large buffers now.
    del a, b, target, loss_weight
    return coefficient, float(result.x[-1]), metadata


def transform_tail_features(keys,tables,prior):
    values=np.empty((len(keys),3*len(tables)),dtype='float32')
    for j,table in enumerate(tables):
        key=pd.Series(keys[:,j]);count=key.map(table['count']).fillna(0).to_numpy(dtype='float64')
        sums=key.map(table['sum']).fillna(0).to_numpy(dtype='float64');rate=(sums+50*prior)/(count+50)
        values[:,3*j:3*j+3]=np.column_stack([rate,np.log1p(count),np.sqrt(rate*(1-rate)/(count+51))])
    assert np.isfinite(values).all()
    return values


def crossfit_tail_features(keys,labels,inner):
    values=np.empty((len(keys),3*keys.shape[1]),dtype='float32');maps=[];priors=[]
    for fit,val in inner:
        tables=[pd.DataFrame(dict(k=keys[fit,j],y=labels[fit])).groupby('k',sort=False).y.agg(['sum','count']) for j in range(keys.shape[1])]
        prior=float(labels[fit].mean());values[val]=transform_tail_features(keys[val],tables,prior);maps.append(tables);priors.append(prior)
    return values,maps,priors


class InteractionTargetBank:
    """Fixed three-way keys; all label-derived maps exclude inner held-out rows."""
    specs = [
        ('merchant_category','amount50','is_foreign_transaction'),
        ('merchant_category','risk10','is_new_merchant'),
        ('merchant_category','velocity5','ip_country_mismatch'),
        ('merchant_category','auth_method','channel'),
        ('channel','auth_method','is_new_merchant'),
        ('channel','device_type','used_vpn'),
        ('auth_method','cvv_retry_count','is_foreign_transaction'),
        ('card_type','channel','is_foreign_transaction'),
        ('merchant_category','amount50','balance500'),
        ('channel','amount50','velocity5'),
        ('auth_method','risk10','is_ai_generated_scam_attempt'),
        ('merchant_category','age10','cardage12'),
        ('device_type','channel','ip_country_mismatch'),
        ('channel','hour6','day_of_week'),
        ('merchant_category','hours2','txn_count_last_24h'),
        ('auth_method','amount50','cvv_retry_count'),
        ('merchant_category','is_foreign_transaction','ip_country_mismatch'),
        ('merchant_category','channel','is_new_merchant')]
    bands = dict(amount50=('amount_usd',50), risk10=('merchant_risk_score',10),
        velocity5=('velocity_score',5), balance500=('account_balance_usd',500),
        age10=('customer_age',10), cardage12=('card_age_months',12),
        hour6=('time_of_day_hour',6), hours2=('hours_since_last_txn',2))

    @classmethod
    def keys(cls, frame):
        needed={c for spec in cls.specs for c in spec if c not in cls.bands}
        raw={c:frame[c].astype(str).reset_index(drop=True) for c in sorted(needed)}
        for name,(column,width) in cls.bands.items():
            raw[name]=pd.Series(np.floor(frame[column].to_numpy(dtype='float64')/width).astype('int64')).astype(str)
        return [(raw[a]+'|'+raw[b],raw[a]+'|'+raw[b]+'|'+raw[c]) for a,b,c in cls.specs]

    @staticmethod
    def table(keys, labels):
        return pd.DataFrame(dict(k=np.asarray(keys),y=labels)).groupby('k',sort=False).y.agg(['sum','count'])

    @staticmethod
    def encode(keys, tables, prior):
        out=np.empty((len(keys[0][0]),54),dtype='float32')
        for j,((parent,child),(pt,ct)) in enumerate(zip(keys,tables)):
            pc=parent.map(pt['count']).fillna(0).to_numpy(dtype='float64')
            ps=parent.map(pt['sum']).fillna(0).to_numpy(dtype='float64')
            cc=child.map(ct['count']).fillna(0).to_numpy(dtype='float64')
            cs=child.map(ct['sum']).fillna(0).to_numpy(dtype='float64')
            backoff=(ps+50*prior)/(pc+50)
            posterior=(cs+50*backoff)/(cc+50)
            z=logit(posterior.clip(1e-6,1-1e-6));p=logit(backoff.clip(1e-6,1-1e-6))
            out[:,3*j:3*j+3]=np.column_stack([z,z-p,np.log1p(cc)])
        assert np.isfinite(out).all()
        return out

    def fit_transform(self, frame, labels, inner):
        keys=self.keys(frame);out=np.full((len(frame),54),np.nan,dtype='float32');self.maps=[];self.priors=[]
        seen=np.zeros(len(frame),dtype='int8')
        for fit,val in inner:
            assert not np.intersect1d(fit,val).size
            tables=[(self.table(a.iloc[fit],labels[fit]),self.table(b.iloc[fit],labels[fit])) for a,b in keys]
            prior=float(labels[fit].mean());self.maps.append(tables);self.priors.append(prior)
            out[val]=self.encode([(a.iloc[val],b.iloc[val]) for a,b in keys],tables,prior);seen[val]+=1
        assert np.all(seen==1) and np.isfinite(out).all()
        return out

    def transform(self, frame, inner_id):
        return self.encode(self.keys(frame),self.maps[inner_id],self.priors[inner_id])


class FourierCorrection:
    def __init__(self, fit):
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        categorical = fit.select_dtypes(exclude=['number', 'bool']).columns.tolist()
        numeric = fit.columns.difference(categorical, sort=False).tolist()
        self.preprocess = ColumnTransformer([
            ('numeric', StandardScaler(), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ]).fit(fit)
        rng = np.random.default_rng(20261128)
        pair_ids = rng.integers(len(fit), size=(10000, 2))
        a, b = (self.preprocess.transform(fit.iloc[pair_ids[:, i]]) for i in range(2))
        d2 = max(float(np.median(np.sum((a-b)**2, axis=1))), 1e-8)
        self.gamma = np.repeat(np.array([.25, 1.])/d2, 128)
        self.weights = rng.normal(size=(a.shape[1], 256))*np.sqrt(2*self.gamma)
        self.phase = rng.uniform(0, 2*np.pi, 256)

    def transform(self, rows):
        return np.cos(self.preprocess.transform(rows)@self.weights+self.phase)/8

    def training_design(self, rows):
        design = np.empty((len(rows), 256))
        for start in range(0, len(rows), 10000):
            section = slice(start, start+10000)
            design[section] = self.transform(rows.iloc[section])
        return design


class AtypicalityBank:
    fields = ('amount_usd', 'distance_from_home_km', 'hours_since_last_txn', 'velocity_score')
    groups = ('channel', 'merchant_category')

    def __init__(self, fit):
        self.overall = {field: np.sort(fit[field].to_numpy()) for field in self.fields}
        self.grouped = {
            group: {key: {field: np.sort(frame[field].to_numpy()) for field in self.fields}
                    for key, frame in fit.groupby(group, sort=False)}
            for group in self.groups
        }

    @staticmethod
    def midrank(sorted_values, query):
        left = np.searchsorted(sorted_values, query, side='left')
        right = np.searchsorted(sorted_values, query, side='right')
        return (left + right) * .5 / len(sorted_values)

    def transform(self, frame):
        pooled = {field: self.midrank(self.overall[field], frame[field].to_numpy()) for field in self.fields}
        features = []
        for group in self.groups:
            keys = frame[group].to_numpy()
            for field in self.fields:
                query = frame[field].to_numpy()
                base = pooled[field]
                conditional = base.copy()
                for key, table in self.grouped[group].items():
                    matches = keys == key
                    values = table[field]
                    weight = len(values) / (len(values) + 200.)
                    conditional[matches] += weight * (self.midrank(values, query[matches])-base[matches])
                tail = -np.log(np.maximum(2*np.minimum(conditional, 1-conditional), 1/(len(self.overall[field])+1)))
                features.extend((conditional-base, tail))
        return np.column_stack(features)


class ExcessRiskBank(InteractionTargetBank):
    specs = [InteractionTargetBank.specs[i] for i in (0, 1, 2, 3, 5, 6, 8, 15)]

    def fit_transform(self, frame, raw_features, labels, inner, categorical):
        keys = [child for _, child in self.keys(frame)]
        self.maps = []
        output = np.full((len(frame), len(keys)), np.nan, dtype="float32")
        numeric = [column for column in raw_features if column not in categorical]
        for map_id, (fit, held_out) in enumerate(inner):
            assert not np.intersect1d(fit, held_out).size
            fit_labels = labels[fit]
            fit_raw = raw_features.iloc[fit]
            expected = np.full(len(fit), np.nan)
            split = StratifiedKFold(3, shuffle=True, random_state=ENCODING_SEED + map_id)
            for train_rows, query_rows in split.split(fit_raw, fit_labels):
                transform = ColumnTransformer([
                    ("numeric", StandardScaler(), numeric),
                    ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
                ])
                learner = make_pipeline(transform, LogisticRegression(C=.1, solver="newton-cholesky", max_iter=100))
                learner.fit(fit_raw.iloc[train_rows], fit_labels[train_rows])
                assert learner[-1].n_iter_[0] < 100
                expected[query_rows] = learner.predict_proba(fit_raw.iloc[query_rows])[:, 1]
            assert np.isfinite(expected).all()
            residual = fit_labels - expected
            variance = expected * (1 - expected)
            tables = []
            for col, key in enumerate(keys):
                moments = pd.DataFrame({"key": key.iloc[fit].to_numpy(), "residual": residual, "variance": variance})
                sums = moments.groupby("key", sort=False).sum()
                table = (sums.residual / (sums.variance + 5)).clip(-2, 2)
                output[held_out, col] = key.iloc[held_out].map(table).fillna(0).to_numpy()
                tables.append(table)
            self.maps.append(tables)
        assert np.isfinite(output).all()
        return output

    def transform(self, frame, inner_id):
        keys = self.keys(frame)
        return np.column_stack([
            child.map(table).fillna(0).to_numpy(dtype="float32")
            for (_, child), table in zip(keys, self.maps[inner_id])
        ])


class SourceFrequencyBank:
    """E61 conditional source frequency ratios, with synthetic counts isolated by map."""

    group_columns = ('merchant_category', 'channel')
    bucket_sizes = (6, 5, 4)
    amount_edges = (10, 25, 50, 100, 250)
    distance_edges = (1, 5, 20, 100)

    def __init__(self, source, numeric_source):
        self.categories = [sorted(source[c].unique()) for c in self.group_columns]
        self.source_counts = self.counts(self.keys(source, numeric_source))

    def keys(self, frame, numerics):
        amount = numerics['amount_usd']
        assert len(numerics) == len(frame) and amount.str.fullmatch(r'[0-9]+(?:\.[0-9]+)?').all()
        fraction = amount.str.extract(r'^[0-9]+(?:\.([0-9]+))?$', expand=False).fillna('')
        precision = fraction.str.rstrip('0').str.len().clip(upper=3).to_numpy()
        buckets = [np.searchsorted(self.amount_edges, amount.astype(float), side='right'),
                   np.searchsorted(self.distance_edges, numerics['distance_from_home_km'].astype(float), side='right'),
                   precision]
        codes = [pd.Categorical(frame[c], categories=levels).codes.astype(int) + 1
                 for c, levels in zip(self.group_columns, self.categories)]
        return np.column_stack([group * width + bucket for bucket, width in zip(buckets, self.bucket_sizes)
                                for group in codes]).astype(np.int16)

    def counts(self, keys):
        return [np.bincount(keys[:, i], minlength=(len(self.categories[i % 2])+1)*width).reshape(-1, width)
                for i, width in enumerate(np.repeat(self.bucket_sizes, 2))]

    @staticmethod
    def ratio(synthetic, source):
        def smooth(counts):
            totals = counts.sum(axis=0)
            prior = (totals + 1) / (totals.sum() + len(totals))
            return (counts + 50 * prior) / (counts.sum(axis=1, keepdims=True) + 50)

        supported = (source >= 20) & (synthetic >= 100)
        return np.where(supported, np.log(smooth(synthetic) / smooth(source)).clip(-2, 2), 0.).ravel()

    def fit_transform(self, keys, inner):
        self.maps = []
        result = np.full(keys.shape, np.nan, dtype=np.float32)
        for j, (fit, held) in enumerate(inner):
            self.maps.append([self.ratio(syn, src) for syn, src in zip(self.counts(keys[fit]), self.source_counts)])
            result[held] = self.transform(keys[held], j)
        assert np.isfinite(result).all()
        return result

    def transform(self, keys, map_id):
        return np.column_stack([values[keys[:, i]] for i, values in enumerate(self.maps[map_id])]).astype(np.float32)


def rescale_response_maps(tables, reference_rows, map_rows):
    """E54 effective sample size: scale successes and support together."""
    ratio=float(reference_rows)/float(map_rows)
    assert 0 < ratio <= 1 and map_rows>0
    result={}
    for key,table in tables.items():
        assert list(table)==['sum','count'] and np.isfinite(table.to_numpy()).all()
        assert (table['count']>=0).all() and (table['sum']>=0).all() and (table['sum']<=table['count']).all()
        result[key]=table.astype('float64')*ratio
    return result


def response_reliability(key, table, prior):
    """Support and posterior-mean uncertainty from the supplied fit-only map."""
    count = key.map(table['count']).fillna(0).to_numpy(dtype='float64')
    sums = key.map(table['sum']).fillna(0).to_numpy(dtype='float64')
    probability = (sums + 50*prior)/(count + 50)
    uncertainty = np.sqrt(probability*(1-probability)/(count+51))
    values = np.column_stack([np.log1p(count),uncertainty]).astype('float32')
    assert np.isfinite(values).all() and np.all(count>=0)
    return values


def negative_cleanlab_policy(labels, quality, pruned):
    """Retain all observed positives; reuse outer-isolated Cleanlab flags."""
    labels = np.asarray(labels)
    quality = np.asarray(quality, dtype='float64')
    pruned = np.asarray(pruned)
    assert labels.shape == quality.shape == pruned.shape and np.array_equal(np.unique(labels), [0, 1])
    assert np.isfinite(quality).all() and np.all((quality >= 0) & (quality <= 1))
    assert np.all((pruned == 0) | (pruned == 1))
    removed = (pruned == 1) & (labels == 0)
    keep = ~removed
    counts = np.bincount(labels, minlength=2)
    assert removed.sum() <= int(.02*counts[0]) and np.all(keep[labels == 1])
    restored = np.zeros(len(labels), dtype='float64')
    weighted = np.zeros(len(labels), dtype='float64')
    raw = .25 + .75*quality
    for c in (0, 1):
        ids = keep & (labels == c)
        mass = counts[c]/len(labels)*int(keep.sum())
        restored[ids] = mass/int(ids.sum())
        weighted[ids] = raw[ids]*mass/raw[ids].sum()
    assert np.all(restored[keep] > 0) and np.all(weighted[keep] > 0)
    return dict(keep=keep, removed=removed.astype('int8'), restored=restored, weighted=weighted,
        metadata=dict(original_class_counts=counts.tolist(), removed_negative=int(removed.sum()),
            removed_positive=0, kept_rows=int(keep.sum()), quality_floor=.25,
            restored_class_sums=[float(restored[labels==c].sum()) for c in (0,1)],
            weighted_class_sums=[float(weighted[labels==c].sum()) for c in (0,1)]))


def cleanlab_training_policy(labels, predicted_positive):
    """Training-partition-only quality weighting and conservatively capped pruning."""
    from cleanlab.rank import get_label_quality_scores
    from cleanlab.filter import find_label_issues
    from cleanlab.count import compute_confident_joint
    labels = np.asarray(labels, dtype='int8').copy()
    positive = np.asarray(predicted_positive, dtype='float64').copy()
    assert positive.shape == labels.shape and np.array_equal(np.unique(labels), [0, 1])
    assert np.isfinite(positive).all() and np.all((positive >= 0) & (positive <= 1))
    positive = positive.clip(1e-6, 1-1e-6)
    probabilities = np.column_stack([1-positive, positive])
    quality = get_label_quality_scores(labels, probabilities, method='self_confidence', adjust_pred_probs=True)
    issues = find_label_issues(labels, probabilities, filter_by='prune_by_noise_rate',
        frac_noise=.25, min_examples_per_class=20, n_jobs=1)
    joint = compute_confident_joint(labels, probabilities)
    assert quality.shape == labels.shape and np.isfinite(quality).all()
    assert np.all((quality >= 0) & (quality <= 1))
    weight = .25 + .75 * quality
    pruned = np.zeros(len(labels), dtype=bool)
    counts, flagged_counts, pruned_counts = [], [], []
    for c in (0, 1):
        group = labels == c
        count = int(group.sum())
        weight[group] /= weight[group].mean()
        flagged = np.flatnonzero(group & issues)
        chosen = flagged[np.argsort(quality[flagged], kind='stable')[:int(np.floor(.02*count))]]
        pruned[chosen] = True
        counts.append(count); flagged_counts.append(len(flagged)); pruned_counts.append(len(chosen))
        assert abs(float(weight[group].sum())-count) < 1e-6
    restore = np.zeros(len(labels), dtype='float64')
    for c in (0, 1):
        kept = (labels == c) & ~pruned
        assert kept.sum() >= .98*counts[c]
        restore[kept] = counts[c]/kept.sum()
    restore[~pruned] /= restore[~pruned].mean()
    metadata = dict(class_counts=counts, raw_flagged_counts=flagged_counts,
        pruned_counts=pruned_counts, quality_quantiles=np.quantile(quality,[0,.01,.1,.5,.9,1]).tolist(),
        class_weight_sums=[float(weight[labels==c].sum()) for c in (0,1)],
        weight_range=[float(weight.min()),float(weight.max())],
        confident_joint=np.asarray(joint,dtype='int64').tolist(),
        method='self_confidence', adjust_pred_probs=True, quality_floor=.25,
        filter_by='prune_by_noise_rate', frac_noise=.25, per_class_prune_cap=.02,
        restored_weighted_positive_fraction=float(np.dot(restore,labels)/restore.sum()),
        limitation='Suspected label issues, not verified errors. No target relabeling.')
    return dict(quality=quality, weight=weight, raw_issues=np.asarray(issues,dtype='int8'),
        pruned=pruned.astype('int8'), restored_weight=restore, metadata=metadata)


class SmoothInteractionBank:
    """E39 preparation: append-only smooth terms fitted on actual training rows.

    Not wired into an experiment until its remote resource/numerical probe passes.
    The caller retains its complete C2 Design and appends this separately scaled
    block, allowing a separate penalty without changing the old feature objective.
    """
    pairs = (
        ('amount_usd', 'account_balance_usd'),
        ('velocity_score', 'txn_count_last_24h'),
        ('velocity_score', 'hours_since_last_txn'),
        ('merchant_risk_score', 'amount_usd'),
        ('customer_age', 'card_age_months'),
    )

    def __init__(self, chunk_rows=50000):
        assert isinstance(chunk_rows, int) and 0 < chunk_rows <= 50000
        self.chunk_rows = chunk_rows

    def _raw(self, frame):
        bases = {}
        for column, spline in self.splines.items():
            raw = frame[[column]].to_numpy(dtype='float64')
            assert np.isfinite(raw).all(), ('Nonfinite spline input', column)
            bases[column] = spline.transform(raw).astype('float32')
        blocks = []
        for left, right in self.pairs:
            a, b = bases[left], bases[right]
            blocks.append((a[:, :, None] * b[:, None, :]).reshape(len(frame), -1))
        category = self.auth.transform(frame[['auth_method']])
        risk = bases['merchant_risk_score']
        blocks.append((category[:, :, None] * risk[:, None, :]).reshape(len(frame), -1))
        result = np.concatenate(blocks, axis=1).astype('float32', copy=False)
        assert result.shape == (len(frame), len(self.feature_names))
        assert np.isfinite(result).all()
        return result

    def fit(self, frame):
        assert len(frame) > 0
        self.fit_rows = len(frame)
        self.splines, self.knots = {}, {}
        columns = list(dict.fromkeys(c for pair in self.pairs for c in pair))
        for column in columns:
            raw = frame[[column]].to_numpy(dtype='float64')
            assert np.isfinite(raw).all(), ('Nonfinite spline fit input', column)
            knots = np.unique(np.quantile(raw[:, 0], np.linspace(0, 1, 4)))
            # Discrete counts can have duplicate quantiles. Deduplicate before
            # fitting, record the result, and fail rather than omit a whole pair.
            assert len(knots) >= 2, ('Insufficient distinct spline knots', column)
            spline = SplineTransformer(n_knots=len(knots), degree=3,
                knots=knots[:, None], include_bias=False, extrapolation='constant')
            spline.fit(raw)
            self.splines[column], self.knots[column] = spline, knots.tolist()
        self.auth = OneHotEncoder(handle_unknown='ignore', sparse_output=False,
            dtype=np.float32).fit(frame[['auth_method']])
        self.feature_names = []
        for left, right in self.pairs:
            for j in range(self.splines[left].n_features_out_):
                for k in range(self.splines[right].n_features_out_):
                    self.feature_names.append(f'smooth_{left}__{right}__{j}_{k}')
        for category in self.auth.categories_[0]:
            for j in range(self.splines['merchant_risk_score'].n_features_out_):
                self.feature_names.append(f'smooth_auth_{category}__risk__{j}')
        assert len(self.feature_names) == len(set(self.feature_names)) <= 256
        self.scaler = StandardScaler()
        for start in range(0, len(frame), self.chunk_rows):
            self.scaler.partial_fit(self._raw(frame.iloc[start:start + self.chunk_rows]))
        assert int(self.scaler.n_samples_seen_) == len(frame)
        assert np.isfinite(self.scaler.mean_).all() and np.isfinite(self.scaler.scale_).all()
        self.metadata = dict(fit_rows=len(frame), pairs=[list(p) for p in self.pairs],
            knot_rule='Four training quantiles; deduplicate; require two distinct',
            knots=self.knots, degree=3, extrapolation='constant',
            auth_categories=self.auth.categories_[0].tolist(),
            feature_names=self.feature_names,
            constant_columns=int(np.sum(self.scaler.var_ == 0)),
            output_columns=len(self.feature_names), chunk_rows=self.chunk_rows,
            training_output_bytes=4 * len(frame) * len(self.feature_names))
        return self

    def transform(self, frame):
        assert hasattr(self, 'metadata'), 'Fit on actual training rows first'
        result = np.empty((len(frame), len(self.feature_names)), dtype='float32')
        for start in range(0, len(frame), self.chunk_rows):
            stop = min(start + self.chunk_rows, len(frame))
            result[start:stop] = self.scaler.transform(self._raw(frame.iloc[start:stop]))
        assert np.isfinite(result).all()
        return result

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class FeatureRecipe:
    """Learn maps on the actual fit partition; cross-fit supervised training features."""
    def __init__(self, pack, encoding_seed=ENCODING_SEED):
        self.packs = [pack] if isinstance(pack, str) else pack
        self.encoding_seed = encoding_seed
        self.tables = {}
        self.encoder = None
        self.onehot = None
        self.spline = None
        self.numeric_encoder = None

    def fit_transform(self, frame, labels):
        self.tables = {}
        learned = set(self.packs) & {'frequency', 'groupstats', 'distribution', 'target', 'source_reference'}
        keys = category_keys(frame) if learned else None
        if 'frequency' in self.packs:
            for c in keys:
                self.tables['frequency_' + c] = (c, keys[c].value_counts(normalize=True), 0.0)
        if 'groupstats' in self.packs:
            for c in cats:
                self.tables['group_count_' + c] = (c, frame.groupby(c).size(), 0.0)
                for value in ['amount_usd', 'velocity_score', 'distance_from_home_km', 'merchant_risk_score']:
                    grouped = frame.groupby(c)[value].agg(['mean', 'std'])
                    for statistic in ['mean', 'std']:
                        name = 'group_' + c + '_' + value + '_' + statistic
                        fallback = frame[value].mean() if statistic == 'mean' else frame[value].std()
                        self.tables[name] = (c, grouped[statistic], float(fallback))
            for value in ['amount_usd', 'velocity_score']:
                grouped = frame.groupby('merchant_category')[value].agg(['min', 'max', 'nunique'])
                for statistic in ['min', 'max', 'nunique']:
                    self.tables['merchant_' + value + '_' + statistic] = ('merchant_category', grouped[statistic], 0.0)
        if 'distribution' in self.packs:
            for c in ['merchant_category', 'auth_method', 'channel']:
                for value in ['amount_usd', 'velocity_score']:
                    grouped = frame.groupby(c)[value].quantile([0.25, 0.5, 0.75]).unstack()
                    for q in [0.25, 0.5, 0.75]:
                        self.tables[f'quantile_{c}_{value}_{q}'] = (c, grouped[q], float(frame[value].quantile(q)))
                bucket = pd.cut(frame.amount_usd, [0, 25, 50, 100, 250, np.inf], right=False, labels=False)
                histogram = pd.crosstab(frame[c], bucket, normalize='index')
                for b in range(5):
                    rates = histogram[b] if b in histogram else pd.Series(0.0, index=histogram.index)
                    self.tables[f'hist_{c}_amount_{b}'] = (c, rates, float((bucket == b).mean()))
        if 'source_reference' in self.packs:
            source_keys = category_keys(S)
            prior = float(sy.mean())
            for c in source_keys:
                aggregate = pd.DataFrame({'key': source_keys[c], 'target': sy}).groupby('key').target.agg(['sum', 'count'])
                rate = (aggregate['sum'] + 100 * prior) / (aggregate['count'] + 100)
                self.tables['source_rate_' + c] = (c, rate, prior)
                self.tables['source_count_' + c] = (c, aggregate['count'], 0.0)
        training_te = None
        if 'target' in self.packs:
            self.encoder = TargetEncoder(target_type='binary', smooth=100.0, cv=5,
                                         shuffle=True, random_state=self.encoding_seed)
            training_te = self.encoder.fit_transform(keys, labels)
        if 'onehot_features' in self.packs:
            self.onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
            self.onehot.fit(frame[cats])
        if 'spline_features' in self.packs:
            self.spline_columns = [c for c in nums if frame[c].nunique() > 12]
            self.spline = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation='constant')
            self.spline.fit(frame[self.spline_columns])
        numeric_te = None
        if 'value_encoding' in self.packs:
            self.numeric_encoder = TargetEncoder(target_type='binary', smooth=20.0, cv=5,
                                                  shuffle=True, random_state=self.encoding_seed)
            numeric_te = self.numeric_encoder.fit_transform(value_keys(frame), labels)
        return self._apply(frame, keys, training_te, numeric_te)

    def transform(self, frame):
        keys = category_keys(frame) if self.tables or self.encoder is not None else None
        encoded = self.encoder.transform(keys) if self.encoder is not None else None
        numeric_te = self.numeric_encoder.transform(value_keys(frame)) if self.numeric_encoder is not None else None
        return self._apply(frame, keys, encoded, numeric_te)

    def _apply(self, frame, keys, encoded, numeric_te=None):
        extra = {}
        for name, (column, mapping, fallback) in self.tables.items():
            extra[name] = keys[column].map(mapping).fillna(fallback).to_numpy(dtype='float32')
        if 'groupstats' in self.packs:
            for c in cats:
                for value in ['amount_usd', 'velocity_score', 'distance_from_home_km', 'merchant_risk_score']:
                    mean = extra['group_' + c + '_' + value + '_mean']
                    extra['relative_' + c + '_' + value] = frame[value].to_numpy() / (np.abs(mean) + 1)
        if encoded is not None:
            for j, c in enumerate(keys.columns):
                extra['target_mean_' + c] = encoded[:, j].astype('float32')
        if self.onehot is not None:
            values = self.onehot.transform(frame[cats])
            for j, name in enumerate(self.onehot.get_feature_names_out(cats)):
                extra['onehot_' + name] = values[:, j]
        if self.spline is not None:
            values = self.spline.transform(frame[self.spline_columns]).astype('float32')
            for j in range(values.shape[1]):
                extra['spline_' + str(j)] = values[:, j]
        if numeric_te is not None:
            for j, c in enumerate(self.numeric_encoder.feature_names_in_):
                extra['value_target_' + c] = numeric_te[:, j].astype('float32')
        if extra:
            frame = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
        assert frame.shape[1] <= (1536 if ROUND >= 11 else 512), 'Keep the cumulative matrix bounded'
        numeric = frame.select_dtypes(include='number')
        assert not np.isinf(numeric.to_numpy()).any()
        return frame


# A unique-category test catches accidental fit().transform() target leakage.
toy_x = np.array([['category_' + str(i)] for i in range(20)], dtype=object)
toy_y = np.array([0, 1] * 10)
toy_encoder = TargetEncoder(target_type='binary', smooth=0, cv=5, shuffle=True, random_state=SPLIT_SEED)
assert np.allclose(toy_encoder.fit_transform(toy_x, toy_y), 0.5)
print('TARGET_ENCODING_SELF_CHECK passed', flush=True)

ALL_PACKS = ['activity', 'amount', 'authentication', 'digits', 'pairs', 'frequency',
             'groupstats', 'distribution', 'target', 'source_reference', 'bins',
             'onehot_features', 'spline_features', 'source_geometry']
configs = [
    dict(name='xgb_regularized', family='xgb', pack=ALL_PACKS,
         params=dict(max_depth=2, min_child_weight=80, reg_lambda=30, colsample_bytree=1.0),
         hypothesis='Stronger regularization reduces noise from the full cumulative feature union'),
    dict(name='catboost', family='cat', pack=ALL_PACKS,
         hypothesis='Symmetric GPU trees provide different errors with the same cumulative features'),
    dict(name='resmlp', family='nn', pack=ALL_PACKS,
         hypothesis='Residual GPU neural network adds smooth nonlinear model diversity'),
    dict(name='xgb_interactions', family='xgb', pack=ALL_PACKS,
         params=dict(max_depth=3, min_child_weight=80, reg_lambda=30, colsample_bytree=1.0),
         hypothesis='Slightly deeper regularized trees use interactions in the full feature union'),
]
if ROUND >= 6:
    ALL_PACKS.append('value_encoding')
    configs = [dict(name='glm_boost', family='glm_boost', pack=ALL_PACKS,
                    hypothesis='Logistic additive model plus four-leaf residual trees with all cumulative features')]
if ROUND in (7, 9):
    configs = [dict(name='glm_encoding_seed', family='glm_boost', pack=ALL_PACKS,
                    encoding_seed=SPLIT_SEED + (101 if ROUND == 7 else 202),
                    hypothesis='Vary cross-fitted encoding partitions while retaining all features and model parameters')]
if ROUND == 8:
    configs = [dict(name='tabm', family='tabm', pack=ALL_PACKS,
                    hypothesis='TabM with numeric embeddings and an additive skip improves neural diversity on the full recipe')]
summary['feature_packs'] = ALL_PACKS
summary['inspiration'] = {
    'url': 'https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm',
    'adaptation': 'Shared cumulative features, source geometry, diverse GPU trees and neural net, fixed blend before learned stacking',
    'next_stages': ['LightGBM and TabM/RealMLP candidates',
                    'Fully nested 5x5 base predictions for an isolated logistic stack',
                    'Fold-isolated teacher/student pseudo-labeling if stacking is useful',
                    'Seed averaging and full-data refits of validated recipes'],
    'limits': '60 minutes remote training; no architecture or feature ablation grid; no local training',
}
if ROUND == 6:
    summary['inspiration']['dataset_specific_source'] = 'https://www.kaggle.com/code/yashteotia/s6e11-beginner-expert-every-step-measured'
    summary['inspiration']['next_stages'] = [
        'Average cross-fitting encoding seeds for the validated additive model',
        'Evaluate a TabM or RealMLP model with the same cumulative feature union on Kaggle GPU',
        'Build an outer-isolated regularized logistic stack only after confirming complementary base errors',
        'Test fold-isolated pseudo-labeling and full-data refits after stack validation',
    ]
    summary['inspiration']['default_recipe_note'] = (
        'Default to the complete validated GLM-plus-trees recipe. The separate tiny-tree recipe '
        'exceeded the first batch compute budget; its incomplete OOF predictions are excluded.')
REFERENCE = {'oof_auc': 0.9473149578873743,
             'fold_auc': json.dumps([0.949990446837017, 0.9471297551517166, 0.9467301125422471,
                                     0.94575816900143, 0.9469430104213756])}
summary['reference_digit_auc'] = 0.9476976236517467
if ROUND >= 7:
    REFERENCE = {'oof_auc': 0.9503946497366003,
                 'fold_auc': json.dumps([0.9528310988506099, 0.9493739824212809, 0.9497439700881307,
                                         0.9497787829524549, 0.9502864218779998])}
    summary['reference_model'] = 'r6_glm_boost'
    summary['reference_current_auc'] = REFERENCE['oof_auc']

def preprocessing(frame, encoding):
    categorical = frame.select_dtypes(include='object').columns.tolist()
    numeric = [c for c in frame if c not in categorical]
    if encoding == 'onehot':
        return ColumnTransformer([
            ('numeric', SimpleImputer(strategy='median'), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), categorical),
        ], sparse_threshold=1.0)
    continuous = [c for c in numeric if frame[c].nunique() > 12]
    discrete = [c for c in numeric if c not in continuous]
    return ColumnTransformer([
        ('smooth', make_pipeline(SplineTransformer(n_knots=5, degree=3, include_bias=False,
                                                   extrapolation='constant', sparse_output=True),
                                  StandardScaler(with_mean=False)), continuous),
        ('discrete', StandardScaler(), discrete),
        ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), categorical),
    ], sparse_threshold=1.0)

def encode_native(fit, *others):
    fit = fit.copy()
    others = [frame.copy() for frame in others]
    for c in fit.select_dtypes(include='object'):
        dtype = pd.CategoricalDtype(sorted(fit[c].unique()))
        fit[c] = fit[c].astype(dtype)
        for frame in others:
            frame[c] = frame[c].astype(dtype)
    return (fit, *others)

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                   nn.Dropout(0.15), nn.Linear(width, width))

    def forward(self, x):
        return x + self.block(x)


class TabularResidual(nn.Module):
    def __init__(self, n_numeric, cardinalities, prior):
        super().__init__()
        dimensions = [min(16, max(2, int(c ** 0.5))) for c in cardinalities]
        self.embeddings = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cardinalities, dimensions)])
        self.input = nn.Linear(n_numeric + sum(dimensions), 128)
        self.blocks = nn.Sequential(nn.SiLU(), ResidualBlock(128), ResidualBlock(128),
                                    nn.LayerNorm(128), nn.SiLU())
        self.output = nn.Linear(128, 1)
        nn.init.constant_(self.output.bias, float(logit(prior)))

    def forward(self, numerical, categorical):
        x = torch.cat([numerical] + [e(categorical[:, j]) for j, e in enumerate(self.embeddings)], dim=1)
        return self.output(self.blocks(self.input(x))).squeeze(1)


class NeuralEstimator:
    def __init__(self, seed):
        self.seed = seed

    def tensorize(self, frame):
        numeric = self.scaler.transform(frame[self.numeric]).astype('float32').clip(-10, 10)
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(0).to_numpy(dtype='int64')
                                       for c in self.categorical])
        return torch.as_tensor(numeric, device='cuda'), torch.as_tensor(categorical, device='cuda')

    def fit(self, frame, labels, stop=None, stop_y=None, epochs=None):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.n_features_in_ = frame.shape[1]
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.scaler = StandardScaler().fit(frame[self.numeric])
        self.maps = {c: {v: j + 1 for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        self.net = TabularResidual(len(self.numeric), [len(self.maps[c]) + 1 for c in self.categorical], labels.mean()).cuda()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.0007, weight_decay=0.01)
        data = self.tensorize(frame)
        target = torch.as_tensor(labels.astype('float32'), device='cuda')
        validation = self.tensorize(stop) if stop is not None else None
        best_score, best_epoch = -np.inf, 1
        for epoch in range(1, (epochs or 35) + 1):
            self.net.train()
            order = torch.randperm(len(labels), device='cuda')
            for index in order.split(4096):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(self.net(data[0][index], data[1][index]), target[index])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            if validation is not None:
                score = roc_auc_score(stop_y, self.predict_tensors(validation))
                if score > best_score:
                    best_score, best_epoch = float(score), epoch
                if epoch - best_epoch >= 6:
                    break
        self.rounds_ = epochs or best_epoch
        self.inner_auc_ = None if validation is None else best_score
        del data, target, validation
        return self

    def predict_tensors(self, data):
        self.net.eval()
        with torch.inference_mode():
            output = [self.net(data[0][i:i + 16384], data[1][i:i + 16384]).sigmoid().cpu().numpy()
                      for i in range(0, len(data[0]), 16384)]
        return np.concatenate(output)

    def predict_proba(self, frame):
        positive = self.predict_tensors(self.tensorize(frame))
        return np.column_stack([1 - positive, positive])


class TabularEnsemble(nn.Module):
    """TabM with per-feature numeric/category embeddings and a shared additive path."""
    def __init__(self, n_numeric, cardinalities, selected, prior):
        super().__init__()
        dimensions = [min(16, max(2, int(c ** 0.5))) for c in cardinalities]
        self.categories = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cardinalities, dimensions)])
        self.selected = selected
        self.numeric_weight = nn.Parameter(torch.randn(len(selected), 8) * 0.1)
        self.numeric_bias = nn.Parameter(torch.linspace(-2, 2, 8).repeat(len(selected), 1))
        width = n_numeric + sum(dimensions) + len(selected) * 8
        self.tabm = TabM.make(n_num_features=width, d_out=1, n_blocks=2, d_block=192,
                             dropout=0.1, k=16, arch_type='tabm-mini', start_scaling_init='normal')
        self.additive = nn.Linear(n_numeric, 1)
        nn.init.zeros_(self.additive.weight)
        nn.init.constant_(self.additive.bias, float(logit(prior)))
        if self.tabm.output.bias is not None:
            nn.init.zeros_(self.tabm.output.bias)

    def forward(self, numeric, categorical):
        embedded = torch.relu(numeric[:, self.selected, None] * self.numeric_weight + self.numeric_bias).flatten(1)
        inputs = torch.cat([numeric, embedded] + [e(categorical[:, j]) for j, e in enumerate(self.categories)], dim=1)
        return self.tabm(inputs).squeeze(-1) + self.additive(numeric)


class TabMEstimator(NeuralEstimator):
    def numeric_values(self, frame):
        values = frame[self.numeric].to_numpy(dtype='float32', copy=True)
        values = np.sign(values) * np.log1p(np.abs(values))
        for j, c in enumerate(self.numeric):
            if c.startswith(('target_mean_', 'value_target_', 'source_rate_')):
                values[:, j] = logit(frame[c].to_numpy().clip(1e-5, 1 - 1e-5))
        return values

    def tensorize(self, frame):
        numeric = self.scaler.transform(self.numeric_values(frame)).astype('float32').clip(-10, 10)
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(0).to_numpy(dtype='int64')
                                       for c in self.categorical])
        return torch.as_tensor(numeric, device='cuda'), torch.as_tensor(categorical, device='cuda')

    def fit(self, frame, labels, stop=None, stop_y=None, epochs=None):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.n_features_in_ = frame.shape[1]
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.scaler = StandardScaler().fit(self.numeric_values(frame))
        self.maps = {c: {v: j + 1 for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        selected = [self.numeric.index(c) for c in source_continuous if c in self.numeric]
        self.net = TabularEnsemble(len(self.numeric), [len(self.maps[c]) + 1 for c in self.categorical], selected, labels.mean()).cuda()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0.0003)
        data = self.tensorize(frame)
        target = torch.as_tensor(labels.astype('float32'), device='cuda')
        validation = self.tensorize(stop) if stop is not None else None
        best_score, best_epoch, best_state = -np.inf, 1, None
        for epoch in range(1, (epochs or 40) + 1):
            self.net.train()
            order = torch.randperm(len(labels), device='cuda')
            for index in order.split(2048):
                optimizer.zero_grad(set_to_none=True)
                logits = self.net(data[0][index], data[1][index])
                assert logits.shape == (len(index), 16)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target[index, None].expand_as(logits))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            if validation is not None:
                score = roc_auc_score(stop_y, self.predict_tensors(validation))
                print('TABM_EPOCH', epoch, float(score), flush=True)
                if score > best_score:
                    best_score, best_epoch = float(score), epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                if epoch - best_epoch >= 8:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.rounds_ = epochs or best_epoch
        self.inner_auc_ = None if validation is None else best_score
        del data, target, validation, best_state
        return self

    def predict_tensors(self, data):
        self.net.eval()
        with torch.inference_mode():
            output = [self.net(data[0][i:i + 4096], data[1][i:i + 4096]).sigmoid().mean(dim=1).cpu().numpy()
                      for i in range(0, len(data[0]), 4096)]
        return np.concatenate(output)


class SmallTreeEstimator:
    """Optional additive logit initialization followed by tiny residual trees."""
    def __init__(self, seed, use_glm):
        self.seed, self.use_glm = seed, use_glm

    def glm_design(self, frame, fitting=False):
        numeric = frame[self.numeric].to_numpy(dtype='float32', copy=True)
        # Stabilize large numeric prefixes without discarding any existing feature.
        numeric = np.sign(numeric) * np.log1p(np.abs(numeric))
        for j, c in enumerate(self.numeric):
            if c.startswith(('target_mean_', 'value_target_', 'source_rate_')):
                numeric[:, j] = logit(frame[c].to_numpy().clip(1e-5, 1 - 1e-5))
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(-1).to_numpy(dtype='float32')
                                       for c in self.categorical])
        design = np.column_stack([numeric, categorical])
        if fitting:
            self.scaler = StandardScaler().fit(design)
        return self.scaler.transform(design)

    def fit(self, frame, labels, stop=None, stop_y=None, rounds=None):
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.maps = {c: {v: j for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        self.dtypes = {c: pd.CategoricalDtype(sorted(frame[c].unique())) for c in self.categorical}
        initial, initial_stop = None, None
        if self.use_glm:
            self.glm = LogisticRegression(C=0.1, solver='newton-cholesky', max_iter=100, tol=1e-7)
            design = self.glm_design(frame, fitting=True)
            with warnings.catch_warnings():
                warnings.filterwarnings('error', category=ConvergenceWarning)
                self.glm.fit(design, labels)
            initial = self.glm.decision_function(design)
            del design
            if stop is not None:
                initial_stop = self.glm.decision_function(self.glm_design(stop))
        fit = lgb.Dataset(self.tree_design(frame), label=labels, init_score=initial,
                          feature_name=[f'f{j}' for j in range(frame.shape[1])])
        valid = [] if stop is None else [lgb.Dataset(self.tree_design(stop), label=stop_y,
                                                    init_score=initial_stop, reference=fit)]
        params = dict(objective='binary', metric='auc', num_leaves=4, max_depth=-1,
                      learning_rate=0.04, min_data_in_leaf=150, lambda_l2=20,
                      feature_fraction=1.0, verbosity=-1, num_threads=4,
                      device_type='cpu', seed=self.seed, deterministic=True, force_col_wise=True)
        self.booster = lgb.train(params, fit, num_boost_round=rounds or 3500,
                                 valid_sets=valid,
                                 callbacks=[] if rounds is not None else [lgb.early_stopping(150, verbose=False)])
        self.rounds_ = rounds or self.booster.best_iteration
        self.inner_auc_ = None if stop is None else float(self.booster.best_score['valid_0']['auc'])
        if self.use_glm:
            print('GLM_CONVERGED', int(self.glm.n_iter_[0]), flush=True)
        return self

    def tree_design(self, frame):
        frame = frame.copy()
        for c, dtype in self.dtypes.items():
            frame[c] = frame[c].astype(dtype)
        frame.columns = [f'f{j}' for j in range(frame.shape[1])]
        return frame

    def predict_proba(self, frame):
        score = self.booster.predict(self.tree_design(frame), raw_score=True)
        if self.use_glm:
            # Dataset init_score is deliberately not stored in the booster.
            score += self.glm.decision_function(self.glm_design(frame))
        positive = expit(score)
        return np.column_stack([1 - positive, positive])


if ROUND == 8:
    smoke = TabularEnsemble(4, [3, 4], [0, 1], 0.1).cuda()
    smoke_logits = smoke(torch.randn(64, 4, device='cuda'), torch.zeros(64, 2, dtype=torch.long, device='cuda'))
    assert smoke_logits.shape == (64, 16)
    smoke_loss = nn.functional.binary_cross_entropy_with_logits(smoke_logits, torch.zeros_like(smoke_logits))
    smoke_loss.backward()
    assert torch.isfinite(smoke_loss) and all(torch.isfinite(p.grad).all() for p in smoke.parameters() if p.grad is not None)
    del smoke, smoke_logits, smoke_loss
    torch.cuda.empty_cache()
    print('TABM_GPU_FORWARD_BACKWARD_SELF_CHECK passed', flush=True)

# Deterministic/source-only expansion is shared by every model; fitted transforms remain fold-local.
XX, TT = engineer(X, ALL_PACKS), engineer(T, ALL_PACKS)
print('STATIC_FEATURES', XX.shape[1], flush=True)


def run(config, seed=MODEL_SEED):
    name = PREFIX + config['name']
    began = time.monotonic()
    scores, rounds, inner_scores, feature_counts = [], [], [], []
    oof = np.full(len(y), np.nan, dtype=np.float32)
    test_pred = np.zeros(len(T), dtype=np.float64)
    pack, source_weight = config.get('pack', 'raw'), config.get('source_weight', 0)
    encoding_seed = config.get('encoding_seed', ENCODING_SEED)
    xx, tt = XX, TT
    family = config.get('family', 'xgb')
    params = dict(max_depth=2, min_child_weight=20, reg_lambda=10, learning_rate=0.045,
                  subsample=0.85, colsample_bytree=0.9, tree_method='hist', device='cuda',
                  eval_metric='auc', enable_categorical=config.get('encoding') != 'onehot',
                  random_state=seed, n_jobs=2)
    params.update(config.get('params', {}))
    print('START', name, json.dumps(config), flush=True)
    progress = summary.setdefault('fold_progress', {}).setdefault(name, {})
    try:
        for f, (tr, va) in enumerate(folds):
            checkpoint_key = 'checkpoint_' + name + '_f' + str(f)
            if str(f) in progress:
                saved = progress[str(f)]
                oof[va] = predictions[checkpoint_key]
                test_pred += predictions['meta_test_f' + str(f)] / 5
                scores.append(saved['auc']); rounds.append(saved['rounds'])
                inner_scores.append(saved['inner_auc']); feature_counts.append(saved['features'])
                print('RESUMED_FOLD', name, f, flush=True)
                continue
            outer_x, outer_y = xx.iloc[tr], y[tr]
            inner_tr, inner_va = train_test_split(np.arange(len(tr)), test_size=0.15,
                                                  stratify=outer_y, random_state=STOP_SEED + f + 1)
            assert not set(tr[inner_tr]).intersection(va)
            assert not set(tr[inner_va]).intersection(va)
            assert set(np.unique(y[va])) == {0, 1}
            if family == 'spline':
                # This fixed recipe has no early-stopping or parameter-selection access to outer labels.
                model = make_pipeline(preprocessing(outer_x, 'spline'),
                                      LogisticRegression(C=0.5, solver='lbfgs', max_iter=600, tol=0.0001))
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', category=ConvergenceWarning)
                    model.fit(outer_x, outer_y)
                vp = model.predict_proba(xx.iloc[va])[:, 1]
                tp = model.predict_proba(tt)[:, 1]
                rounds.append(int(model[-1].n_iter_.max()))
            else:
                def augment(frame, labels):
                    assert source_weight == 0, 'Source data is used as reference features, not appended'
                    return frame, labels, np.ones(len(labels), dtype=np.float32)

                def fit_estimator(fit_frame, labels, stop_frame=None, stop_labels=None, count=None):
                    if family == 'tabm':
                        model = TabMEstimator(seed).fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family in ('lgb', 'glm_boost'):
                        model = SmallTreeEstimator(seed, family == 'glm_boost').fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family == 'nn':
                        model = NeuralEstimator(seed).fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family == 'cat':
                        categorical = fit_frame.select_dtypes(include='object').columns.tolist()
                        model = CatBoostClassifier(iterations=count or 1800, depth=4, learning_rate=0.04,
                            l2_leaf_reg=30, random_strength=1, loss_function='Logloss', eval_metric='AUC',
                            task_type='GPU', devices='0', thread_count=2, random_seed=seed,
                            cat_features=categorical, allow_writing_files=False, verbose=False)
                        model.fit(fit_frame, labels,
                                  **({'eval_set': (stop_frame, stop_labels), 'early_stopping_rounds': 120}
                                     if stop_frame is not None else {}))
                        assert model.get_param('task_type') == 'GPU'
                        rounds = count or int(model.get_best_iteration()) + 1
                        score = model.get_best_score().get('validation', {}).get('AUC')
                        return model, rounds, score
                    # Encode against the current fit categories; unknowns become missing.
                    encoded = encode_native(fit_frame, *([stop_frame] if stop_frame is not None else []))
                    model = XGBClassifier(**params, n_estimators=count or 2200,
                                          **({'early_stopping_rounds': 120} if stop_frame is not None else {}))
                    model.fit(encoded[0], labels, verbose=False,
                              **({'eval_set': [(encoded[1], stop_labels)]} if stop_frame is not None else {}))
                    assert json.loads(model.get_booster().save_config())['learner']['generic_param']['device'].startswith('cuda')
                    return model, count or int(model.best_iteration) + 1, float(model.best_score) if count is None else None

                fit_x, fit_y, fit_w = augment(outer_x.iloc[inner_tr], outer_y[inner_tr])
                stop_x, stop_y = outer_x.iloc[inner_va], outer_y[inner_va]
                recipe = FeatureRecipe(pack, encoding_seed)
                fit_x = recipe.fit_transform(fit_x, fit_y)
                stop_x = recipe.transform(stop_x)
                probe, count, inner_score = fit_estimator(fit_x, fit_y, stop_x, stop_y)
                inner_scores.append(inner_score)
                rounds.append(count)
                if ROUND >= 7:
                    probe_view = encode_native(fit_x, stop_x)[1] if family == 'xgb' else stop_x
                    probe_pred = probe.predict_proba(probe_view)[:, 1].astype('float32')
                    assert len(probe_pred) == len(inner_va) and np.isfinite(probe_pred).all()
                    predictions['meta_index_f' + str(f)] = tr[inner_va].astype('int64')
                    predictions['meta_probe_f' + str(f)] = probe_pred
                del probe, fit_x, fit_y, fit_w, stop_x, recipe
                gc.collect()
                torch.cuda.empty_cache()

                fit_x, fit_y, fit_w = augment(outer_x, outer_y)
                recipe = FeatureRecipe(pack, encoding_seed)
                fit_x = recipe.fit_transform(fit_x, fit_y)
                valid_x, test_x = recipe.transform(xx.iloc[va]), recipe.transform(tt)
                model, _, _ = fit_estimator(fit_x, fit_y, count=count)
                if family == 'xgb':
                    _, valid_z, test_z = encode_native(fit_x, valid_x, test_x)
                else:
                    valid_z, test_z = valid_x, test_x
                vp, tp = model.predict_proba(valid_z)[:, 1], model.predict_proba(test_z)[:, 1]
                if ROUND >= 7:
                    predictions['meta_test_f' + str(f)] = tp.astype('float32')
                feature_counts.append(int(fit_x.shape[1]))
                del fit_x, fit_y, fit_w, valid_z, test_z, valid_x, test_x, recipe
            assert np.isfinite(vp).all() and np.isfinite(tp).all()
            oof[va] = vp
            test_pred += tp / 5
            scores.append(float(roc_auc_score(y[va], vp)))
            print('FOLD', name, f, 'auc', scores[-1], 'rounds', rounds[-1], 'features', feature_counts[-1], flush=True)
            if ROUND >= 10:
                predictions[checkpoint_key] = np.asarray(vp, dtype=np.float32)
                progress[str(f)] = dict(auc=scores[-1], rounds=int(rounds[-1]),
                                        inner_auc=inner_scores[-1], features=feature_counts[-1])
                persist()
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert np.isfinite(oof).all()
        predictions[name + '_oof'], predictions[name + '_test'] = oof, test_pred.astype(np.float32)
        baseline = REFERENCE if SPLIT_SEED == 20261104 else None
        record = {'run_id': name, 'status': 'complete', 'hypothesis': config['hypothesis'],
                  'config': json.dumps(config), 'parameters': json.dumps(params) if family == 'xgb' else family + ' fixed recipe; see maintained source',
                  'split_seed': SPLIT_SEED, 'model_seed': seed, 'encoding_seed': encoding_seed,
                  'cv': 'stratified-5fold-inner-stopping-refit',
                  'fingerprints': json.dumps(fingerprints), 'versions': json.dumps(versions),
                  'execution': 'Kaggle CPU' if family in ('spline', 'lgb', 'glm_boost') else 'Kaggle GPU',
                  'seconds': time.monotonic() - began, 'fold_auc': json.dumps(scores),
                  'fold_std': float(np.std(scores)), 'oof_auc': float(roc_auc_score(y, oof)),
                  'selected_rounds': json.dumps(rounds), 'inner_auc': json.dumps(inner_scores),
                  'feature_counts': json.dumps(feature_counts),
                  'prediction_keys': name + '_oof,' + name + '_test'}
        if baseline:
            deltas = np.array(scores) - np.array(json.loads(baseline['fold_auc']))
            record.update(delta_vs_baseline=record['oof_auc'] - baseline['oof_auc'],
                          fold_deltas=json.dumps(deltas.tolist()), fold_wins=int((deltas > 0).sum()))
        records.append(record)
        persist()
        print('COMPLETE', name, record['oof_auc'], 'seconds', record['seconds'], flush=True)
        return record
    except Exception as error:
        records.append({'run_id': name, 'status': 'failed', 'reason': repr(error),
                        'seconds': time.monotonic() - began})
        persist()
        print('FAILED', name, repr(error), flush=True)
        if isinstance(error, TimeoutError):
            raise
        return None

if ROUND >= 10:
    # An explicitly attached prior notebook output can resume completed folds.
    resume_path = os.environ.get('FRAUD_RESUME_DIR')
    if resume_path:
        resume = Path(resume_path)
        old = json.loads((resume / 'summary.json').read_text())
        for key in ['fingerprints', 'code_sha256', 'fold_sha256', 'split_seed',
                    'encoding_seed', 'stopping_seed', 'feature_packs']:
            expected = os.environ.get('FRAUD_RESUME_PARENT_CODE_SHA256', summary[key]) if key == 'code_sha256' else summary[key]
            assert old[key] == expected, 'Resume mismatch: ' + key
        if os.environ.get('FRAUD_RESUME_PARENT_CODE_SHA256'):
            summary['resume_parent_code_sha256'] = os.environ['FRAUD_RESUME_PARENT_CODE_SHA256']
        assert all(old['versions'].get(k) == v for k, v in versions.items()), 'Resume library mismatch'
        with np.load(resume / 'predictions.npz', allow_pickle=False) as saved:
            predictions.update({key: saved[key] for key in saved.files})
        summary['fold_progress'] = old.get('fold_progress', {})
        summary['c1_progress'] = old.get('c1_progress', {})
        if ROUND == 33:
            summary['cleanlab_inner_progress'] = old.get('cleanlab_inner_progress', {})
            if 'cleanlab_student_progress' in old:
                summary['cleanlab_student_progress'] = old['cleanlab_student_progress']
def run_c1_batch():
    """Fold-first E11/E12/E13; all three learners share one cumulative release."""
    cpu_density = ROUND == 56
    cpu_frequency = ROUND == 57
    sparse_digits = ROUND == 58
    atypicality = ROUND == 60
    fourier = ROUND == 62
    count_tree = ROUND == 63
    replay_e58 = sparse_digits or atypicality or fourier or count_tree
    correction_kind = "count_tree" if count_tree else "fourier" if fourier else "atypicality" if atypicality else "sparse_digits"
    use_gpu = not (cpu_density or cpu_frequency or replay_e58)
    if use_gpu:
        import cupy as cp
        import cuml
        import inspect
        from cuml.linear_model import LogisticRegression as GpuLogistic
        assert torch.cuda.is_available(), 'C1 requires a Kaggle GPU'
        versions.update(cuml=cuml.__version__, cupy=cp.__version__)
    from transformers import GPT2TokenizerFast
    from sklearn.model_selection import KFold
    import xgboost as xgb

    if ROUND in (33, 35):
        import urllib.request
        wheel_specs = [
            ('cleanlab', '2.9.0', 'https://files.pythonhosted.org/packages/87/8a/612ba4408b0b21c7ca8cf5671d61ddb5499e675bcec3058e6f48839672cb/cleanlab-2.9.0-py3-none-any.whl', '9a317d9ba547c388dd15fffec71fcf838cda1404ef4034b6865da78be6603f4e'),
            ('termcolor', '2.4.0', 'https://files.pythonhosted.org/packages/d9/5f/8c716e47b3a50cbd7c146f45881e11d9414def768b7cd9c5e6650ec2a80a/termcolor-2.4.0-py3-none-any.whl', '9297c0df9c99445c2412e832e882a7884038a25617c60cea2ad69488d4040d63'),
            ('tqdm', '4.67.1', 'https://files.pythonhosted.org/packages/d0/30/dc54f88dd4a2b5dc8a0279bdd7270e735851848b762aeb1c1184ed1f6b14/tqdm-4.67.1-py3-none-any.whl', '26445eca388f82e72884e0d580d5464cd801a3ea01e63e5601bdff9ba6a48de2'),
        ]
        wheels = []
        for package, version, url, sha in wheel_specs:
            wheel = Path('/tmp') / url.rsplit('/', 1)[1]
            urllib.request.urlretrieve(url, wheel)
            assert hashlib.sha256(wheel.read_bytes()).hexdigest() == sha
            wheels.append(str(wheel))
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', *wheels], check=True, timeout=180)
        for package, version, _, _ in wheel_specs:
            assert importlib.metadata.version(package) == version
            versions[package] = version
        versions['scipy'] = importlib.metadata.version('scipy')
        summary['cleanlab_wheels'] = {p: dict(version=v, url=u, sha256=h) for p,v,u,h in wheel_specs}
    import transformers
    versions['transformers'] = transformers.__version__
    if ROUND == 14 and os.environ.get('FRAUD_RESUME_DIR'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                        'pytabkit==1.8.0'], check=True, timeout=180)
        versions.update({p: importlib.metadata.version(p) for p in
                         ['pytabkit', 'pytorch-lightning', 'torchmetrics']})
    if os.environ.get('FRAUD_RESUME_DIR'):
        assert versions == old['versions'], 'Resume GPU library mismatch'
    revision = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
    tokenizer = GPT2TokenizerFast.from_pretrained('openai-community/gpt2', revision=revision)
    token_columns = ['amount_usd', 'account_balance_usd', 'hours_since_last_txn', 'distance_from_home_km']
    widths = dict(zip(token_columns, [50, 500, 2, 5]))
    token_settings = dict(model='openai-community/gpt2', revision=revision,
                          spelling='one leading space plus original CSV value; no float32 conversion',
                          reference='cdeotte s6e9/common/bpe.py; same leading space, adapted CSV spelling')
    summary.update(feature_release='C2' if ROUND in (15, 16, 17, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63) else 'C1', planned_experiments=['E11', 'E12', 'E13'], tokenizer=token_settings)
    if ROUND in (15, 16, 17, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63):
        teacher_started = time.monotonic()
        raw_basis = [c for c in nums if S[c].nunique() > 2]
        assert len(raw_basis) == 13
        for c in raw_basis:
            XX['raw_linear_' + c] = XX[c]
            TT['raw_linear_' + c] = TT[c]
        teacher_settings = dict(raw_C=.1, spline_C=.02, knots=5, degree=3,
            tree_iterations=400, tree_depth=4, tree_learning_rate=.04, tree_l2=10,
            seed=MODEL_SEED, training_data='Independent original rows only',
            rows=len(S), positives=int(sy.sum()), raw_basis_columns=raw_basis)
        for kind, c_value in [('raw', .1), ('spline', .02), ('tree', None)]:
            if kind == 'tree':
                teacher = CatBoostClassifier(iterations=400, depth=4, learning_rate=.04,
                    l2_leaf_reg=10, random_seed=MODEL_SEED, thread_count=2,
                    task_type='CPU', allow_writing_files=False, verbose=False)
                teacher.fit(S, sy, cat_features=cats)
            else:
                teacher_transforms = [('raw', StandardScaler(), nums),
                    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats)]
                if kind == 'spline':
                    teacher_transforms.append(('splines', make_pipeline(StandardScaler(),
                        SplineTransformer(n_knots=5, degree=3, knots='uniform',
                            include_bias=False, extrapolation='linear')), source_continuous))
                teacher = make_pipeline(ColumnTransformer(teacher_transforms),
                    LogisticRegression(C=c_value, solver='newton-cholesky', tol=1e-8, max_iter=200))
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    teacher.fit(S, sy)
                assert int(teacher[-1].n_iter_.max()) < 200
            for frame in [XX, TT]:
                probability = np.empty(len(frame), dtype='float32')
                for start in range(0, len(frame), 50000):
                    probability[start:start + 50000] = teacher.predict_proba(frame.iloc[start:start + 50000][features])[:, 1]
                assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
                frame['source_rate_teacher_' + kind] = probability
            del teacher
            gc.collect()
        summary['source_teachers'] = dict(teacher_settings, seconds=time.monotonic() - teacher_started)
        print('C2_SOURCE_TEACHERS_COMPLETE', json.dumps(summary['source_teachers']), flush=True)
    # Label-free unique-value tokenization avoids one million repeated tokenizer calls.
    tail_inputs={}
    for path, frame in [(COMP / 'train.csv', XX), (COMP / 'test.csv', TT)]:
        spelling = pd.read_csv(path, usecols=token_columns, dtype=str, keep_default_na=False)
        for c in token_columns:
            values = spelling[c].unique().tolist()
            encoded = tokenizer([' ' + v for v in values], add_special_tokens=False)['input_ids']
            assert all(len(ids) for ids in encoded)
            if ROUND in (44,48,52,53,54,55,57,58, 60, 62, 63) and c=='amount_usd':
                tail_inputs['train' if frame is XX else 'test']=np.column_stack([spelling[c].map({v:'_'.join(map(str,ids[-n:])) for v,ids in zip(values,encoded)}).to_numpy() for n in (1,2)])
            for n in (1, 2):
                lookup = {v: '_'.join(map(str, ids[:n])) for v, ids in zip(values, encoded)}
                frame[f'bpe{n}_{c}'] = spelling[c].map(lookup).to_numpy()
    del spelling, tokenizer
    if use_gpu:
        cp.cuda.Device(0).use()
        gpu_options = dict(tol=1e-6, max_iter=2000, output_type='numpy', fit_intercept=True)
        if 'penalty_normalized' in inspect.signature(GpuLogistic).parameters:
            gpu_options['penalty_normalized'] = True
        summary['solver_refinement'] = dict(backend='GPU proximal Newton with accelerated proximal quadratic solves',
            precision='float64', trigger_kkt=1e-5, final_kkt_limit=1e-5, polish_target=1e-6,
            max_newton_steps=20, max_quadratic_steps=20000, quadratic_kkt=1e-8,
            chunk_rows=8192, line_search_steps=30,
            reference='Lee, Sun, Saunders (2014), doi:10.1137/130921428',
            objective='Same C and L1 ratio; unpenalized intercept; penalty normalized by row count')

    def polish_glm(a, labels, coefficient, intercept, c_value, ratio, force=False):
        free, total = cp.cuda.runtime.memGetInfo()
        assert a.nbytes * 2 * 1.3 < free - total * .20, 'Float64 polishing memory guard'
        high = cp.asarray(a, order='F').astype(cp.float64, order='F', copy=False)
        target = cp.asarray(labels, dtype=cp.float64)
        n, d = high.shape
        assert d <= 1536
        l1, l2 = ratio / (c_value * n), (1 - ratio) / (c_value * n)
        theta = cp.asarray(np.r_[coefficient, intercept], dtype=cp.float64)
        penalty = cp.r_[cp.full(d, l1), cp.zeros(1)]

        def objective(t):
            z = high @ t[:-1] + t[-1]
            return float((cp.mean(cp.logaddexp(0., z) - target * z)
                + .5 * l2 * cp.dot(t[:-1], t[:-1]) + l1 * cp.abs(t[:-1]).sum()).get())

        def derivatives(t):
            z = high @ t[:-1] + t[-1]
            probability = 1 / (1 + cp.exp(-cp.clip(z, -700, 700)))
            residual = probability - target
            gradient = cp.r_[high.T @ residual / n + l2 * t[:-1], residual.mean()]
            return gradient, probability * (1 - probability)

        def certificate(t, gradient):
            projected = cp.where(t != 0, cp.abs(gradient + penalty * cp.sign(t)),
                                 cp.maximum(cp.abs(gradient) - penalty, 0))
            return float(cp.max(projected).get())

        original = objective(theta)
        current = original
        steps = 0
        for outer in range(20):
            gradient, variance = derivatives(theta)
            kkt = certificate(theta, gradient)
            if kkt < 1e-6 and not (force and outer == 0):
                break
            hessian = cp.zeros((d + 1, d + 1), dtype=cp.float64)
            for start in range(0, n, 8192):
                weighted = high[start:start + 8192] * cp.sqrt(variance[start:start + 8192, None])
                hessian[:d, :d] += weighted.T @ weighted / n
                del weighted
            diagonal = cp.arange(d)
            hessian[diagonal, diagonal] += l2
            cross = high.T @ variance / n
            hessian[:d, d], hessian[d, :d], hessian[d, d] = cross, cross, variance.mean()
            hessian = .5 * (hessian + hessian.T)
            eigenvalues = cp.linalg.eigvalsh(hessian)
            lower, upper = float(eigenvalues[0].get()), float(eigenvalues[-1].get()) * 1.01
            assert lower > 0 and np.isfinite(upper), 'Non-positive logistic Hessian'
            momentum = (np.sqrt(upper) - np.sqrt(lower)) / (np.sqrt(upper) + np.sqrt(lower))
            u, v = theta.copy(), theta.copy()
            quadratic_kkt = np.inf
            for iteration in range(20000):
                proposal = v - (hessian @ (v - theta) + gradient) / upper
                following = cp.sign(proposal) * cp.maximum(cp.abs(proposal) - penalty / upper, 0)
                v = following + momentum * (following - u)
                u = following
                if (iteration + 1) % 50 == 0:
                    quadratic_kkt = certificate(u, hessian @ (u - theta) + gradient)
                    if quadratic_kkt < 1e-8:
                        break
            assert quadratic_kkt < 1e-8, f'Quadratic solve incomplete: {quadratic_kkt}'
            direction = u - theta
            directional = float((gradient @ direction + l1 * (cp.abs(u[:-1]).sum() - cp.abs(theta[:-1]).sum())).get())
            accepted = False
            alpha = 1.
            for line_step in range(30):
                trial = theta + alpha * direction
                candidate = objective(trial)
                if candidate <= current + 1e-4 * alpha * directional + 1e-13:
                    accepted = True
                    theta, current = trial, candidate
                    break
                alpha *= .5
            assert accepted, 'Proximal Newton line search did not improve training objective'
            steps += 1
            print('PROX_NEWTON_STEP', steps, 'quadratic_iterations', iteration + 1,
                  'objective', current, 'alpha', alpha, flush=True)
            del hessian, eigenvalues, u, v, proposal, following, direction, gradient, variance
        gradient, _ = derivatives(theta)
        final_kkt = certificate(theta, gradient)
        assert final_kkt < 1e-6, f'Proximal Newton did not reach stationarity: {final_kkt}'
        assert current <= original + 1e-12
        result = cp.asnumpy(theta)
        del high, target, theta, penalty, gradient
        cp.get_default_memory_pool().free_all_blocks()
        return result[:-1], float(result[-1]), final_kkt, steps, original - current


    def fit_glm(a, labels, elastic=False):
        free, total = cp.cuda.runtime.memGetInfo()
        assert a.nbytes * 2.5 < free - total * .20, 'GPU memory guard: preserve 20% headroom'
        settings = dict(gpu_options, C=.02 if elastic else .1,
                        penalty='elasticnet' if elastic else 'l2')
        if elastic:
            settings['l1_ratio'] = .5
        model = GpuLogistic(**settings)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='.*converg.*')
            model.fit(a, labels.astype('int32'))
        iterations = getattr(model, 'n_iter_', None)
        if iterations is None:
            iterations = getattr(getattr(model, 'solver_model', None), 'num_iters', None)
        assert iterations is not None, 'Cannot verify installed GPU solver convergence'
        iterations = int(np.asarray(iterations).max())
        assert 0 < iterations < settings['max_iter'], 'GPU GLM reached iteration cap'
        coefficient = np.asarray(model.coef_, dtype='float64').reshape(-1)
        intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
        assert np.isfinite(coefficient).all() and np.isfinite(intercept)
        del model
        cp.get_default_memory_pool().free_all_blocks()
        # A line-search exit can occur before the iteration cap. Independently
        # check the penalized logistic KKT conditions instead of trusting that cap.
        device_a = cp.asarray(a)
        w = cp.asarray(coefficient, dtype='float32')
        residual = 1 / (1 + cp.exp(-(device_a @ w + intercept))) - cp.asarray(labels)
        gradient = device_a.T @ residual / len(labels)
        ratio = .5 if elastic else 0.
        strength = 1 / (settings['C'] * len(labels))
        gradient += strength * (1 - ratio) * w
        projected = cp.where(w != 0, cp.abs(gradient + strength * ratio * cp.sign(w)),
                             cp.maximum(cp.abs(gradient) - strength * ratio, 0))
        kkt = max(float(cp.max(projected).get()), abs(float(cp.mean(residual).get())))
        initial_kkt = kkt
        del device_a, w, residual, gradient, projected
        cp.get_default_memory_pool().free_all_blocks()
        refine_iterations = 0
        # Float32 objective sums can stall OWL-QN's line search before the
        # declared stationarity limit. Refine the same convex objective in
        # float64 from the fitted coefficients, without changing C or L1 ratio.
        if kkt >= 1e-5 or len(labels) == 3000 or os.environ.get('FRAUD_SMOKE') == '1':
            coefficient, intercept, kkt, refine_iterations, improvement = polish_glm(
                a, labels, coefficient, intercept, settings['C'], ratio,
                force=(len(labels) == 3000 or os.environ.get('FRAUD_SMOKE') == '1'))
            print('GPU_GLM_PROXIMAL_NEWTON', initial_kkt, kkt, refine_iterations,
                  'objective_improvement', improvement, flush=True)
        assert kkt < 1e-5, f'GPU GLM stationarity check failed after precision refinement: {kkt}'
        summary.setdefault('solver_checks', []).append(dict(elastic=elastic, rows=len(labels),
            columns=a.shape[1], iterations=iterations, initial_kkt_residual=initial_kkt,
            refinement_iterations=refine_iterations, max_kkt_residual=kkt))
        print('GPU_GLM_CONVERGED', elastic, iterations, a.shape, 'kkt', kkt, flush=True)
        return coefficient, intercept, iterations

    if use_gpu:
        # Verify C/objective/intercept equivalence before the expensive feature bank.
        rng = np.random.default_rng(20261103)
        small = rng.normal(size=(3000, 12)).astype('float32')
        labels = (rng.random(3000) < expit(small[:, 0] - .5 * small[:, 1] - 2)).astype('int8')
        cpu = LogisticRegression(C=.1, solver='lbfgs', max_iter=2000, tol=1e-10).fit(small, labels)
        coef, bias, _ = fit_glm(small, labels)
        error = float(np.max(np.abs(cpu.decision_function(small) - (small @ coef + bias))))
        assert error < .005, f'GPU/CPU objective mismatch: {error}'
        elastic_coef, elastic_bias, _ = fit_glm(small, labels, elastic=True)
        elastic_cpu = LogisticRegression(C=.02, penalty='elasticnet', l1_ratio=.5, solver='saga',
            max_iter=2000, tol=1e-9, random_state=MODEL_SEED)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=ConvergenceWarning)
            elastic_cpu.fit(small, labels)
        elastic_error = float(np.max(np.abs(elastic_cpu.decision_function(small) - (small @ elastic_coef + elastic_bias))))
        assert elastic_error < .005, f'GPU/CPU elastic-net objective mismatch: {elastic_error}'
        summary['solver_preflight'] = dict(max_logit_error=error, elastic_max_logit_error=elastic_error,
                                          options=gpu_options, versions=versions.copy())
        del elastic_cpu, elastic_coef
        del small, labels, cpu
        print('SOLVER_PREFLIGHT', json.dumps(summary['solver_preflight']), flush=True)

    contexts = [
        ('merchant_category', 'merchant_risk_score'), ('is_foreign_transaction', 'ip_country_mismatch'),
        ('merchant_category', 'dec_amount_usd'), ('txn_count_last_24h', 'dec_velocity_score'),
        ('merchant_category', 'customer_age'), ('dec_amount_usd', 'dec_merchant_risk_score'),
        ('dec_hours_since_last_txn', 'dec_velocity_score'), ('customer_age', 'dec_merchant_risk_score'),
        ('is_new_merchant', 'day_of_week'), ('is_ai_generated_scam_attempt', 'dec_velocity_score'),
        ('customer_age', 'card_age_months'), ('time_of_day_hour', 'day_of_week'),
        ('txn_count_last_24h', 'customer_age')]
    # Fail on a mistaken input name before any expensive fit.
    for a, b in contexts:
        assert (a.startswith('dec_') or a in XX) and (b.startswith('dec_') or b in XX), (a, b)
    base_keys = nums + [c for c in XX if c.startswith('digitkey_')]
    object_keys = XX.select_dtypes(include='object').columns.tolist()
    registry = base_keys + object_keys + [f'context_{j}' for j in range(13)]
    assert len(registry) == len(set(registry)) and len(registry) <= 128, len(registry)
    summary['response_key_registry'] = registry
    summary['response_smoothing'] = [1, 5, 50]

    class Bank(FeatureRecipe):
        def prepare(self, frame, fit=False):
            frame = frame.copy()
            if fit:
                self.edges = {c: np.unique(np.quantile(frame[c], np.linspace(0, 1, 11)))[1:-1]
                              for c in ['amount_usd', 'velocity_score', 'merchant_risk_score', 'hours_since_last_txn']}
            dec = {f'dec_{c}': pd.Series(np.searchsorted(edges, frame[c], side='right'), index=frame.index)
                   for c, edges in self.edges.items()}
            for j, (a, b) in enumerate(contexts):
                left = dec[a] if a.startswith('dec_') else frame[a]
                right = dec[b] if b.startswith('dec_') else frame[b]
                frame[f'context_{j}'] = left.astype(str) + '|' + right.astype(str)
            return frame

        @staticmethod
        def aggregate(key, labels):
            return pd.DataFrame({'k': key.to_numpy(), 'y': labels}).groupby('k', sort=False).y.agg(['sum', 'count'])

        @staticmethod
        def rate(key, table, prior, smooth):
            count = key.map(table['count']).fillna(0).to_numpy(dtype='float32')
            sums = key.map(table['sum']).fillna(0).to_numpy(dtype='float32')
            return (sums + smooth * prior) / (count + smooth)

        def responses(self, frame, labels=None):
            extra = {}
            fitting = labels is not None
            if fitting:
                self.prior = float(labels.mean())
                self.response_maps = {}
                inner = list(KFold(5, shuffle=True, random_state=ENCODING_SEED).split(frame))
                if ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63):
                    self.response_inner_maps = [{} for _ in range(5)]
                    self.response_inner_priors = [float(labels[fit].mean()) for fit,_ in inner]
            reliability = np.empty((len(frame),2*len(registry)),dtype='float32') if ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63) else None
            for k in registry:
                key = frame[k].astype(str)
                if fitting:
                    table = self.aggregate(key, labels)
                    self.response_maps[k] = table
                else:
                    table = self.response_maps[k]
                values = np.empty((len(frame), 3), dtype='float32')
                if fitting:
                    for inner_id,(fit, val) in enumerate(inner):
                        part = self.aggregate(key.iloc[fit], labels[fit])
                        prior = float(labels[fit].mean())
                        if ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63):
                            self.response_inner_maps[inner_id][k] = part
                            reliability[val,2*registry.index(k):2*registry.index(k)+2] = response_reliability(key.iloc[val],part,prior)
                        for j, smooth in enumerate([1, 5, 50]):
                            values[val, j] = self.rate(key.iloc[val], part, prior, smooth)
                else:
                    if ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63):
                        reliability[:,2*registry.index(k):2*registry.index(k)+2] = response_reliability(key,table,self.prior)
                    for j, smooth in enumerate([1, 5, 50]):
                        values[:, j] = self.rate(key, table, self.prior, smooth)
                for j, smooth in enumerate([1, 5, 50]):
                    extra[f'bank_{smooth}_{k}'] = values[:, j]
            for c, width in widths.items():
                child = frame[c].astype(str)
                for kind, parent in [('bpe', frame['bpe2_' + c]),
                                     ('bin', frame[c + '_bin_' + str(width)])]:
                    def hierarchical(part, val, lab):
                        prior = float(lab.mean()) if lab is not None else self.prior
                        parent_table = self.aggregate(parent.iloc[part], lab) if lab is not None else self.response_maps[parent.name]
                        child_table = self.aggregate(child.iloc[part], lab) if lab is not None else self.response_maps[c]
                        parent_rate = self.rate(parent.iloc[val], parent_table, prior, 50)
                        count = child.iloc[val].map(child_table['count']).fillna(0).to_numpy(dtype='float32')
                        sums = child.iloc[val].map(child_table['sum']).fillna(0).to_numpy(dtype='float32')
                        return (sums + 20 * parent_rate) / (count + 20)
                    values = np.empty(len(frame), dtype='float32')
                    if fitting:
                        for fit, val in inner:
                            values[val] = hierarchical(fit, val, labels[fit])
                    else:
                        values[:] = hierarchical(None, np.arange(len(frame)), None)
                    extra[f'hier_{kind}_{c}'] = values
            if ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63):
                assert np.isfinite(reliability).all()
                self.last_reliability = reliability
                if fitting:
                    self.training_reliability = reliability
            result = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
            assert result.shape[1] <= 1536 and np.isfinite(result.select_dtypes('number').to_numpy()).all()
            return result

        def fit_transform(self, frame, labels):
            prepared = self.prepare(frame, fit=True)
            old = super().fit_transform(prepared, labels)
            return self.responses(old, labels)

        def transform_base(self, frame):
            return super().transform(self.prepare(frame))

        def transform(self, frame):
            return self.responses(self.transform_base(frame))

        def transform_with_response_map(self, frame, inner_id, prepared=None):
            assert ROUND in (38,44,48,52,53,54,55,57,58, 60, 62, 63) and 0 <= inner_id < 5
            original_maps,original_prior = self.response_maps,self.prior
            try:
                self.response_maps = self.response_inner_maps[inner_id]
                self.prior = self.response_inner_priors[inner_id]
                return self.transform(frame) if prepared is None else self.responses(prepared)
            finally:
                self.response_maps,self.prior = original_maps,original_prior

    class Design:
        def __init__(self, device_replay=None):
            self.device_replay = device_replay

        def raw(self, frame):
            a = frame[self.numeric].to_numpy(dtype='float32', copy=True)
            a = np.sign(a) * np.log1p(np.abs(a))
            for j, c in enumerate(self.numeric):
                if c.startswith('raw_linear_'):
                    a[:, j] = frame[c].to_numpy(dtype='float32')
                elif c.startswith(('target_mean_', 'value_target_', 'source_rate_', 'bank_', 'hier_')):
                    a[:, j] = logit(frame[c].to_numpy().clip(1e-6, 1 - 1e-6))
                elif self.device_replay is not None and c in self.device_replay:
                    values = frame.device_type.map(self.device_replay[c]).to_numpy(dtype='float32')
                    assert np.isfinite(values).all() and np.max(np.abs(values-a[:, j]))<=3e-6, c
                    a[:, j] = values
            if self.onehot_columns:
                a = np.column_stack([a, self.onehot.transform(frame[self.onehot_columns])])
            return a

        def fit_transform(self, frame):
            self.numeric = frame.select_dtypes(include='number').columns.tolist()
            self.signed = [c for c in self.numeric if (frame[c] < 0).any()]
            # Original categories already have their retained one-hot channels.
            self.onehot_columns = [c for c in frame.select_dtypes(include='object')
                                   if c not in cats and frame[c].nunique() <= 32]
            if self.onehot_columns:
                self.onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32).fit(frame[self.onehot_columns])
            a = self.raw(frame)
            assert a.shape[1] <= 1536
            self.scaler = StandardScaler().fit(a)
            self.scaler.transform(a, copy=False)
            return a

        def transform(self, frame):
            a = self.raw(frame)
            self.scaler.transform(a, copy=False)
            return a

    # Unique keys must resolve to the cross-fit prior, never their own target.
    toy_keys = pd.Series([f'unique_{i}' for i in range(20)])
    toy_labels = np.array([0, 1] * 10)
    for ft, vl in KFold(5, shuffle=True, random_state=ENCODING_SEED).split(toy_keys):
        table = Bank.aggregate(toy_keys.iloc[ft], toy_labels[ft])
        assert np.allclose(Bank.rate(toy_keys.iloc[vl], table, toy_labels[ft].mean(), 1), toy_labels[ft].mean())
    print('C1_RESPONSE_LEAKAGE_SELF_CHECK passed', flush=True)
    if cpu_density:
        import ctypes
        import resource
        from threadpoolctl import threadpool_limits

        smoke = os.environ.get('FRAUD_SMOKE') == '1'
        config = dict(experiment='E37 class-conditional Gaussian density ratio', projection_width=64,
                      raw_basis_width=13, projection_seed=MODEL_SEED, variance_floor=1e-6,
                      shrinkage=.9, diagonal_control=1., semantic_features=909,
                      blend_weight=.10, threads=4)
        summary.update(density_config=config, planned_experiments=[config['experiment']],
                       validation='Five stratified outer folds, training-only projection, scaling and density fits')
        names = {'density_diagonal': 1., 'density_qda': .9}
        progress = summary.setdefault('c1_progress', {})
        global_started = START

        def fit_density(values, covariance, shrinkage):
            mean = values.mean(axis=0)
            diagonal = np.diag(np.diag(covariance))
            regularized = ((1 - shrinkage) * covariance + shrinkage * diagonal
                           + np.eye(mean.size) * 1e-6)
            factor = np.linalg.cholesky(regularized)
            precision = np.linalg.solve(regularized, np.eye(mean.size))
            return mean, precision, 2 * np.log(np.diag(factor)).sum()

        def margin(features, parameters, prior_margin):
            gaussians = []
            for mean, precision, logdet in parameters:
                centered = features - mean
                gaussians.append(-.5 * (np.einsum('ij,ij->i', centered @ precision, centered) + logdet))
            return gaussians[1] - gaussians[0] + prior_margin

        with threadpool_limits(limits=4):
            for f, (outer, va) in enumerate(folds):
                tr = train_test_split(outer, train_size=90000, stratify=y[outer],
                                      random_state=20261118)[0] if smoke else outer
                rss = int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024
                began = time.monotonic()
                bank = Bank(ALL_PACKS, ENCODING_SEED)
                encoded = bank.fit_transform(XX.iloc[tr], y[tr])
                assert encoded.shape[1] == 909
                design = Design()
                a = design.fit_transform(encoded)
                del encoded
                raw_indices = [i for i, key in enumerate(design.numeric) if key.startswith('raw_linear_')]
                assert len(raw_indices) == 13
                projection = np.random.default_rng(MODEL_SEED).normal(
                    scale=1/8, size=(a.shape[1], 64)).astype(np.float32)

                def project(matrix):
                    return np.column_stack((matrix @ projection, matrix[:, raw_indices]))

                x = project(a)
                del a
                active = x.std(axis=0, dtype='float64') > 1e-8
                assert np.all(active[64:]) and np.any(active[:64])
                scaler = StandardScaler().fit(x[:, active])
                x = scaler.transform(x[:, active]).astype('float64')
                by_class = [x[y[tr] == label] for label in (0, 1)]
                covariances = [np.cov(values, rowvar=False, ddof=0) for values in by_class]
                fits = {kind: [fit_density(values, covariance, shrinkage)
                               for values, covariance in zip(by_class, covariances)]
                        for kind, shrinkage in names.items()}
                logprior = float(logit(np.mean(y[tr])))
                width = int(active.sum())
                del x, by_class, covariances
                gc.collect()
                ctypes.CDLL('libc.so.6').malloc_trim(0)
                fit_seconds = time.monotonic() - began
                began = time.monotonic()
                for kind, params in fits.items():
                    predictions[f'{PREFIX}{kind}_state_f{f}'] = np.concatenate(
                        [np.r_[mean, precision.ravel(), logdet] for mean, precision, logdet in params]
                        + [np.array([logprior])])
                for label, raw, ids in [('foldval',XX,va[:5000] if smoke else va),
                                        ('foldtest',TT,np.arange(5000 if smoke else len(TT)))]:
                    p = {kind: np.empty(len(ids),dtype=np.float32) for kind in fits}
                    for start in range(0,len(ids),10000):
                        part = ids[start:start+10000]
                        x = scaler.transform(project(design.transform(bank.transform(raw.iloc[part])))[:, active]).astype('float64')
                        if start == 0:
                            predictions[f'{PREFIX}audit_f{f}_{label}'] = x[:32].ravel().copy()
                        for kind, parameters in fits.items():
                            p[kind][start:start+len(part)] = expit(margin(x,parameters,logprior))
                    for kind, scores in p.items():
                        assert np.isfinite(scores).all()
                        predictions[f'{PREFIX}{kind}_{label}_f{f}'] = scores
                query_seconds = time.monotonic()-began
                progress[str(f)] = dict(device='cpu', fit_rows=len(tr), labels=[int((y[tr]==c).sum()) for c in (0,1)],
                                        features=909, columns=width, fit_seconds=fit_seconds, query_seconds=query_seconds)
                if smoke:
                    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
                    limit = int(Path('/sys/fs/cgroup/memory.max').read_text())
                    setup = max(0., time.monotonic()-global_started-fit_seconds-query_seconds)
                    seconds = setup+300+1.3*5*(fit_seconds*559968/90000+query_seconds*439976/10000)
                    host = rss + 1.3*max(0,peak-rss)*559968/90000
                    summary.update(status='smoke_complete',resource_probe=dict(
                        setup_seconds=setup, full_seconds_projection=seconds, baseline_rss=rss,
                        peak_rss=peak, host_projection=host, host_limit=limit,
                        gate_passed=bool(seconds<=3600 and host<=.8*limit)))
                    persist()
                    print('DENSITY_RESOURCE_PROBE_COMPLETE', json.dumps(summary['resource_probe']), flush=True)
                    raise SystemExit(0)
                persist()
                print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
                del bank, design, fits, scaler, x
                gc.collect()
                ctypes.CDLL('libc.so.6').malloc_trim(0)
        for kind in names:
            name = PREFIX+kind
            oof = np.empty(len(y),dtype=np.float32)
            for f, (_,va) in enumerate(folds):
                oof[va] = predictions[f'{name}_foldval_f{f}']
            predictions[name+'_oof'] = oof
            predictions[name+'_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0)
            records.append(dict(run_id=name,status='complete',hypothesis=config['experiment'],
                                config=json.dumps(config),split_seed=SPLIT_SEED,
                                oof_auc=float(roc_auc_score(y,oof)),execution='Kaggle CPU'))
        return

    if ROUND == 54:
        import ctypes, resource
        smoke_mode = os.environ.get("FRAUD_SMOKE") == "1"
        fields = ["amount_usd", "account_balance_usd", "hours_since_last_txn",
                  "distance_from_home_km", "velocity_score", "merchant_risk_score"]
        alphabet = "0123456789.-+eE"
        spellings = [pd.read_csv(COMP / f"{name}.csv", usecols=fields, dtype=str,
                                 keep_default_na=False)[fields] for name in ("train", "test")]
        width = max(5, max(int(frame[col].str.len().max()) for frame in spellings for col in fields))
        assert width <= 64
        byte_codes = np.zeros(256, dtype=np.uint8)
        for idx, char in enumerate(alphabet, 1):
            byte_codes[ord(char)] = idx

        def encode_spellings(frame):
            result = np.empty((len(frame), len(fields), width), dtype=np.uint8)
            for j, col in enumerate(fields):
                chars = np.ascontiguousarray(frame[col].to_numpy(dtype=f"S{width}")).view(np.uint8)
                assert np.all((chars == 0) | (byte_codes[chars] > 0))
                result[:, j] = byte_codes[chars].reshape(-1, width)
            return result

        digits = dict(zip(("train", "test"), map(encode_spellings, spellings)))
        del spellings

        class DigitClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(len(alphabet) + 1, 16, padding_idx=0)
                self.position = nn.Embedding(width, 16)
                self.convolutions = nn.ModuleList([nn.Conv1d(16, 32, k, padding=k//2) for k in (3, 5)])
                self.project = nn.Sequential(nn.Linear(1527, 128), nn.LayerNorm(128), nn.ReLU())
                self.head = nn.Sequential(nn.Linear(128 + len(fields)*64, 128), nn.ReLU(), nn.Linear(128, 1))

            def forward(self, a, chars):
                mask = chars.reshape(-1, width) != 0
                chars = chars.reshape(-1, width)
                emb = self.embedding(chars) + self.position(torch.arange(width, device=chars.device))
                emb = (emb * mask.unsqueeze(-1)).transpose(1, 2)
                pools = [layer(emb).relu().masked_fill(~mask[:, None, :], -1).amax(-1).clamp_min(0)
                         for layer in self.convolutions]
                encoded = torch.cat(pools, dim=1).reshape(len(a), -1)
                return self.head(torch.cat((self.project(a), encoded), dim=1)).squeeze(1)

        def build_design(ids):
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            encoded = recipe.fit_transform(XX.iloc[ids], y[ids])
            assert encoded.shape[1] == 909
            design = Design()
            a = design.fit_transform(encoded)
            del encoded
            smooth = SmoothInteractionBank()
            b = smooth.fit_transform(XX.iloc[ids])
            support = StandardScaler()
            c = support.fit_transform(recipe.training_reliability)
            inner_maps = list(KFold(5, shuffle=True, random_state=ENCODING_SEED).split(ids))
            tails, maps, priors = crossfit_tail_features(tail_inputs["train"][ids], y[ids], inner_maps)
            tail_scale = StandardScaler()
            d = tail_scale.fit_transform(tails)
            target_bank = InteractionTargetBank()
            te_scale = StandardScaler()
            e = te_scale.fit_transform(target_bank.fit_transform(XX.iloc[ids], y[ids], inner_maps))
            recipe.training_reliability = recipe.last_reliability = None
            training_blocks = (a, b, c, d, e)
            assert sum(block.shape[1] for block in training_blocks) == 1527

            def query(frame, keys):
                prepared = recipe.transform_base(frame)
                smooth_values = smooth.transform(frame)
                for map_id in range(5):
                    encoded = recipe.transform_with_response_map(frame, map_id, prepared=prepared)
                    yield np.column_stack((
                        design.transform(encoded), smooth_values,
                        support.transform(recipe.last_reliability),
                        tail_scale.transform(transform_tail_features(keys, maps[map_id], priors[map_id])),
                        te_scale.transform(target_bank.transform(frame, map_id)),
                    )).astype(np.float32, copy=False)

            def verify_query(frame, keys):
                for map_id, cached in enumerate(query(frame, keys)):
                    encoded = recipe.transform_with_response_map(frame, map_id)
                    reference = np.column_stack((
                        design.transform(encoded), smooth.transform(frame),
                        support.transform(recipe.last_reliability),
                        tail_scale.transform(transform_tail_features(keys, maps[map_id], priors[map_id])),
                        te_scale.transform(target_bank.transform(frame, map_id)),
                    )).astype(np.float32, copy=False)
                    np.testing.assert_array_equal(reference, cached)

            return training_blocks, query, verify_query

        def query_chunks(query, ids, source):
            raw = XX if source == "train" else TT
            for start in range(0, len(ids), 10000):
                part = ids[start:start+10000]
                yield start, part, query(raw.iloc[part], tail_inputs[source][part])

        @torch.inference_mode()
        def score(net, blocks, chars):
            net.eval()
            probability = np.zeros(len(chars), dtype=np.float64)
            for matrix in blocks:
                for start in range(0, len(chars), 2048):
                    sl = slice(start, start+2048)
                    a = torch.as_tensor(matrix[sl], device="cuda")
                    z = torch.as_tensor(chars[sl], dtype=torch.long, device="cuda")
                    probability[sl] += net(a, z).sigmoid().cpu().numpy() / 5.
            return probability

        def fit_network(training_blocks, ids, seed, epochs, stopping=None):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = DigitClassifier().cuda()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
            loss_fn = nn.BCEWithLogitsLoss()
            chars, labels = digits["train"][ids], y[ids].astype(np.float32)
            best_epoch, best_auc, history = 0, -1., []
            for epoch in range(1, epochs + 1):
                net.train()
                order = rng.permutation(len(ids))
                for start in range(0, len(ids), 2048):
                    ix = order[start:start+2048]
                    batch = np.concatenate([block[ix] for block in training_blocks], axis=1).astype(np.float32, copy=False)
                    a = torch.as_tensor(batch, device="cuda")
                    z = torch.as_tensor(chars[ix], dtype=torch.long, device="cuda")
                    target = torch.as_tensor(labels[ix], device="cuda")
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(net(a, z), target)
                    loss.backward()
                    optimizer.step()
                if stopping is not None:
                    valid_ids, blocks = stopping
                    auc = float(roc_auc_score(y[valid_ids], score(net, blocks, digits["train"][valid_ids])))
                    history.append(auc)
                    if auc > best_auc:
                        best_epoch, best_auc = epoch, auc
            return net, best_epoch, history

        config = dict(experiment="E59 original decimal digit CNN", fields=fields, width=width, embedding=16,
                      filters=32, kernels=[3,5], projection=128, head=128, epochs=12, learning_rate=.001,
                      weight_decay=.01, batch=2048, inner_holdout=.15, cumulative_columns=1527,
                      cached_query_base=True, bounded_training_matrix=True)
        summary["digit_config"] = config
        name = PREFIX+"digit_cnn"
        progress = summary.setdefault("c1_progress", {})
        for f, (outer_tr, va) in enumerate(folds):
            tr = train_test_split(outer_tr, train_size=90000, stratify=y[outer_tr],
                                  random_state=20261118)[0] if smoke_mode else outer_tr
            seed = STOP_SEED + f + 1
            fit_ids, stop_ids = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=seed)
            assert not np.intersect1d(fit_ids, stop_ids).size and not np.intersect1d(tr, va).size
            rss = int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])*1024
            began = time.monotonic()
            training_blocks, query, verify_query = build_design(fit_ids)
            if smoke_mode:
                sample = stop_ids[:32]
                verify_query(XX.iloc[sample], tail_inputs["train"][sample])
                summary["digit_query_equivalence"] = dict(rows=len(sample), maps=5, exact=True)
            del verify_query
            stop_blocks = [np.empty((len(stop_ids), 1527), dtype=np.float32) for _ in range(5)]
            for start, part, blocks in query_chunks(query, stop_ids, "train"):
                for j, block in enumerate(blocks):
                    stop_blocks[j][start:start+len(part)] = block
            del blocks, block, query
            stop_prepare = time.monotonic() - began
            tick = time.monotonic()
            stop_epochs = 2 if smoke_mode else 12
            pilot, chosen, history = fit_network(training_blocks, fit_ids, seed, stop_epochs, (stop_ids, stop_blocks))
            stop_train = time.monotonic() - tick
            del pilot, training_blocks, stop_blocks
            gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0); torch.cuda.empty_cache()
            tick = time.monotonic()
            training_blocks, query, verify_query = build_design(tr)
            del verify_query
            refit_prepare = time.monotonic()-tick
            tick = time.monotonic()
            net, _, _ = fit_network(training_blocks, tr, seed, chosen)
            refit_train = time.monotonic()-tick
            del training_blocks
            tick = time.monotonic()
            queries = {}
            for label, ids, source in [("foldval",va[:5000] if smoke_mode else va,"train"),
                                       ("foldtest",np.arange(5000 if smoke_mode else len(TT)),"test")]:
                prob = np.empty(len(ids),dtype=np.float32)
                for start, part, blocks in query_chunks(query,ids,source):
                    prob[start:start+len(part)] = score(net,blocks,digits[source][part])
                assert np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
                predictions[f"{name}_{label}_f{f}"] = prob
                queries[label] = len(ids)
                del blocks
            query_time = time.monotonic()-tick
            progress[str(f)] = dict(fit_rows=len(tr),inner_fit_rows=len(fit_ids),inner_stop_rows=len(stop_ids),
                                    chosen_epochs=chosen,inner_auc=history,fit_seconds=stop_prepare+stop_train+refit_prepare+refit_train,
                                    query_seconds=query_time,queries=queries,features=1527,device="cuda:0")
            persist();print("C1_FOLD_COMPLETE",f,json.dumps(progress[str(f)]),flush=True)
            if smoke_mode:
                peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
                limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
                _, gpu_total = torch.cuda.mem_get_info()
                gpu_peak = torch.cuda.max_memory_reserved()
                full_fit = stop_prepare + refit_prepare + stop_train*12/stop_epochs + refit_train*12/chosen
                projected = 300+1.3*5*(full_fit*559968/90000+query_time*439976/10000)
                host = rss+1.3*max(0,peak-rss)*559968/90000
                summary.update(status="smoke_complete",resource_probe=dict(
                    full_seconds_projection=projected,host_projection=host,host_limit=limit,
                    gpu_core_projection=gpu_peak,gpu_total_bytes=gpu_total,
                    gate_passed=bool(projected<=10800 and host<=.8*limit and gpu_peak<=.8*gpu_total)))
                persist();print("DIGIT_RESOURCE_PROBE_COMPLETE",json.dumps(summary["resource_probe"]),flush=True)
                raise SystemExit(0)
            del net,query
            gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0); torch.cuda.empty_cache()
        oof = np.empty(len(y), dtype=np.float32)
        for f, (_,va) in enumerate(folds):
            oof[va] = predictions[f"{name}_foldval_f{f}"]
        predictions[name+"_oof"] = oof
        predictions[name+"_test"] = np.mean([predictions[f"{name}_foldtest_f{f}"] for f in range(5)],axis=0)
        records.append(dict(run_id=name,status="complete",hypothesis=config["experiment"],config=json.dumps(config),
                            split_seed=SPLIT_SEED,oof_auc=float(roc_auc_score(y,oof)),
                            fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds])))
        return

    if ROUND in (52, 53, 55, 57, 58, 60, 62, 63):
        import ctypes,resource
        smoke_mode=os.environ.get('FRAUD_SMOKE')=='1'
        config=dict(experiment='E56 interaction target encoding',keys=[list(k) for k in InteractionTargetBank.specs],
            new_columns=54,parent_smoothing=50,child_smoothing=50,new_l2_multiplier=10,
            old_semantic_features=909,smooth_columns=150,support_columns=248,tail_columns=6,
            query_policy='five inner-map probabilities averaged; all response maps matched by inner fold',
            fixed_submission_weights=[.10,.25],exploratory_submissions_authorized=True)
        if ROUND in (53, 58, 60, 62, 63):
            config.update(experiment='E58 excess-risk target encoding', residual_keys=ExcessRiskBank.specs,
                          residual_columns=8, teacher_C=.1, teacher_crossfit_folds=3)
        if ROUND in (55, 57):
            assert source_audit['rows_before'] == source_audit['rows_retained'] == 20000
            raw_frequency_columns = ['amount_usd', 'distance_from_home_km']

            def read_frequency_numerics(file):
                return pd.read_csv(file, usecols=raw_frequency_columns, dtype=str, keep_default_na=False)

            source_frequency_numerics = read_frequency_numerics(SOURCE)
            frequency_bank = SourceFrequencyBank(S, source_frequency_numerics)
            frequency_keys = {domain: frequency_bank.keys(raw, read_frequency_numerics(COMP / f'{domain}.csv'))
                              for domain, raw in [('train', X), ('test', T)]}
            config.update(experiment='E61 conditional source frequency ratios', source_frequency_columns=6,
                          group_columns=SourceFrequencyBank.group_columns, amount_edges=SourceFrequencyBank.amount_edges,
                          distance_edges=SourceFrequencyBank.distance_edges, source_min=20, synthetic_min=100,
                          prior_count=50, clip=2, fixed_submission_weights=[.10], exploratory_submissions_authorized=False)
        if replay_e58:
            from scipy.optimize import minimize
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=4)
        if sparse_digits:
            from sklearn.feature_extraction import FeatureHasher
            cols = ('amount_usd','account_balance_usd','hours_since_last_txn',
                    'distance_from_home_km','velocity_score','merchant_risk_score')
            hasher = FeatureHasher(n_features=2**17, input_type='string', alternate_sign=True, dtype=np.float64)

            def tokens(row):
                count = 0
                for field, value in enumerate(row):
                    point = value.find('.')
                    point = len(value) if point < 0 else point
                    for start in range(len(value)-1):
                        for width in (2, 3):
                            if start + width <= len(value):
                                yield f'{field}:{start-point}:{value[start:start+width]}'
                                count += 1
                                if count == 96:
                                    return

            decimal_rows = {part: pd.read_csv(COMP/f'{part}.csv', usecols=cols, dtype=str,
                                              keep_default_na=False).loc[:, list(cols)]
                            for part in ('train','test')}

            def hashed(part, ids):
                return hasher.transform(tokens(row) for row in decimal_rows[part].iloc[ids].itertuples(index=False,name=None))

        if replay_e58:
            expected = os.environ['FRAUD_E58_ARCHIVE_SHA256']
            saved = np.load(pca_parent_path, allow_pickle=False)
            for key in ('train_id','test_id','target','fold'):
                assert np.array_equal(saved[key], predictions[key]), key
            config.update(ridge=.001, parent_archive_sha256=expected)
            if sparse_digits:
                config.update(experiment='E64 sparse decimal correction', hash_bins=2**17,
                              token_cap=96, gram_sizes=[2,3], fields=cols)
            elif count_tree:
                config.update(experiment='E74 fold-local exact-value counts in shallow trees',
                              count_columns=13, raw_columns=24, rounds=500, leaves=4,
                              min_data_in_leaf=1000, max_bin=63, learning_rate=.03)
            elif fourier:
                config.update(experiment='E71 smooth random Fourier correction', feature_columns=256,
                              feature_seed=20261128, bandwidth_multipliers=[.25, 1.])
            else:
                config.update(experiment='E65 conditional transaction atypicality', feature_columns=16,
                              prior_count=200, groups=AtypicalityBank.groups, fields=AtypicalityBank.fields)

            def recover_device_summaries(f, va):
                key = f'r53_state_f{f}_'
                names = parent_summary['c1_progress'][str(f)]['state_schema']['design_numeric']
                indices = [i for i,name in enumerate(names) if name.startswith('group_device_type_')]
                assert len(indices)==8
                mean, scale = (saved[key+'design_'+stat][indices] for stat in ('mean','scale'))
                ref = saved[f'r53_audit_f{f}_foldtest_excess_risk_map0'].reshape(32,1535)[:,indices]
                anchors = (ref * scale + mean).astype('float32')
                devices = T.device_type.iloc[:32].to_numpy()
                observed = np.unique(devices)
                counts = X.device_type.iloc[folds[f][0]].value_counts()
                missing = set(counts.index)-set(observed)
                assert len(observed)==7 and len(missing)==1
                assert set(counts.index)==set(X.device_type.unique())==set(T.device_type.unique())
                omitted, = missing
                by_device = {}
                checks = {}
                for col,name in enumerate(names[i] for i in indices):
                    values = {}
                    for category in observed:
                        source = anchors[devices==category,col]
                        assert np.array_equal(source,np.full_like(source,source[0])), name
                        values[category] = float(source[0])
                    remaining = mean[col]*int(counts.sum())-sum(int(counts[c])*v for c,v in values.items())
                    values[omitted] = float(np.float32(remaining/int(counts[omitted])))
                    by_device[name] = values
                    checks[name] = X.device_type.iloc[va[:32]].map(values).to_numpy(dtype='float32')
                rebuilt = np.column_stack(list(checks.values()))
                checked = saved[f'r53_audit_f{f}_foldval_excess_risk_map0'].reshape(32,1535)[:,indices]
                standardized = ((rebuilt-mean).astype('float32')/scale).astype('float32')
                error = float(np.max(np.abs(standardized-checked)))
                assert error<=2e-6, ('Archived E58 device summary replay',f,error)
                summary.setdefault('source_device_replay',{})[str(f)] = dict(
                    features=len(indices), devices=len(counts), anchor_rows=32, heldout_rows=32,
                    recovered_from_fit_mean=omitted,
                    maximum_standardized_error=error)
                return by_device
        summary.update(planned_experiments=[config['experiment']],interaction_target_config=config,
            validation='Stratified5fold42; training target maps inner5fold; fixed convex objectives, no stopping-label selection')
        if cpu_frequency:
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=4)
            config.update(solver_backend='cpu', solver_threads=4,
                          initialization='prior intercept then warm start from the same-fold control')

        def release_target():
            gc.collect()
            if use_gpu:
                cp.cuda.runtime.deviceSynchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                torch.cuda.empty_cache()
            ctypes.CDLL('libc.so.6').malloc_trim(0)

        kinds = {52: ['control','interaction_te'], 53: ['interaction_te','excess_risk'],
                 55: ['interaction_te','source_frequency'], 57: ['interaction_te','source_frequency'], 58: ['excess_risk','sparse_digits'], 60: ['excess_risk','atypicality'], 62: ['excess_risk','fourier'], 63: ['excess_risk','raw_tree','count_tree']}[ROUND]
        names = [PREFIX+kind for kind in kinds]
        progress = summary.setdefault('c1_progress',{})
        setup_seconds = time.monotonic() - START
        for f,(outer_tr,va) in enumerate(folds):
            if replay_e58 and smoke_mode and f!=1:
                continue
            tr=train_test_split(outer_tr,train_size=90000,stratify=y[outer_tr],random_state=20261118)[0] if smoke_mode and not replay_e58 else outer_tr
            release_target();began=time.monotonic();rss=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024
            recipe=Bank(ALL_PACKS,ENCODING_SEED);frame=recipe.fit_transform(XX.iloc[tr],y[tr]);assert frame.shape[1]==909
            design=Design(recover_device_summaries(f,va) if replay_e58 else None);a=design.fit_transform(frame);del frame
            smooth=SmoothInteractionBank();b=smooth.fit_transform(XX.iloc[tr]);assert b.shape[1]==150
            support_scaler=StandardScaler().fit(recipe.training_reliability);support=support_scaler.transform(recipe.training_reliability).astype('float32')
            inner=list(KFold(5,shuffle=True,random_state=ENCODING_SEED).split(tr))
            tail,tail_maps,tail_priors=crossfit_tail_features(tail_inputs['train'][tr],y[tr],inner)
            tail_scaler=StandardScaler().fit(tail);tail=tail_scaler.transform(tail).astype('float32')
            target_bank=InteractionTargetBank();te=target_bank.fit_transform(XX.iloc[tr],y[tr],inner)
            te_scaler=StandardScaler().fit(te);te=te_scaler.transform(te).astype('float32')
            training_blocks={'control':[b,support,tail], 'interaction_te':[b,support,tail,te]}
            if ROUND in (53, 58, 60, 62, 63):
                excess_bank = ExcessRiskBank()
                excess = excess_bank.fit_transform(XX.iloc[tr], X.iloc[tr], y[tr], inner, cats)
                excess_scaler = StandardScaler().fit(excess)
                training_blocks['excess_risk'] = training_blocks['interaction_te'] + [excess_scaler.transform(excess).astype('float32')]
                del excess
            if ROUND in (55, 57):
                ratios = frequency_bank.fit_transform(frequency_keys['train'][tr], inner)
                ratio_scaler = StandardScaler().fit(ratios)
                training_blocks['source_frequency'] = training_blocks['interaction_te'] + [ratio_scaler.transform(ratios)]
                del ratios
            if replay_e58:
                key = f'r53_state_f{f}_'
                scalers = dict(design=design.scaler,smooth=smooth.scaler,support=support_scaler,
                               tail=tail_scaler,te=te_scaler,excess=excess_scaler)
                replay_errors = {}
                for block, scaler in scalers.items():
                    replay_errors[block] = {}
                    for field, actual in [('mean', scaler.mean_), ('scale', scaler.scale_)]:
                        reference = saved[key+block+'_'+field]
                        assert actual.shape == reference.shape, (block, field, actual.shape, reference.shape)
                        failed = np.flatnonzero(~np.isclose(actual,reference,rtol=1e-5,atol=1e-7))
                        replay_errors[block][field] = [(int(i), float(actual[i]), float(reference[i])) for i in failed[:20]]
                if any(items for stats in replay_errors.values() for items in stats.values()):
                    if replay_errors['design']['mean'] or replay_errors['design']['scale']:
                        names_by_index = design.numeric + (design.onehot.get_feature_names_out().tolist()
                                                           if design.onehot_columns else [])
                        print('E64_DESIGN_MISMATCH', json.dumps({field:[names_by_index[i] for i,_,_ in items]
                                                                for field,items in replay_errors['design'].items()}), flush=True)
                    raise AssertionError(('Archived E58 scaler replay', f, replay_errors))
                w, c = saved[key+'excess_risk_coef'], float(saved[key+'excess_risk_bias'][0])
                offset = np.full(len(tr),c)
                for start in range(0,len(tr),10000):
                    sl = slice(start,start+10000)
                    offset[sl] += a[sl] @ w[:a.shape[1]]
                    column = a.shape[1]
                    for block in training_blocks['excess_risk']:
                        width = block.shape[1]
                        offset[sl] += block[sl] @ w[column:column+width]
                        column += width
                del a
                if count_tree:
                    import lightgbm as lgb
                    exact = train.iloc[tr]
                    numeric = [c for c in nums if c not in (
                        'is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch',
                        'billing_shipping_mismatch','is_ai_generated_scam_attempt')]
                    assert len(numeric)==13 and len(features)==24
                    frequency = {c:exact[c].value_counts() for c in numeric}
                    categories = {c:{v:i for i,v in enumerate(sorted(X[c].iloc[tr].unique()))} for c in cats}
                    cat_indices = [features.index(c) for c in cats]

                    def tree_inputs(frame, with_counts, fitting=False):
                        raw = [frame[c].map(categories[c]).fillna(-1) if c in cats else frame[c] for c in features]
                        if with_counts:
                            counts = [frame[c].map(frequency[c]).fillna(0).to_numpy() for c in numeric]
                            if fitting:
                                assert min(column.min() for column in counts)>=1
                            raw.extend(np.log1p(column-int(fitting)) for column in counts)
                        return np.column_stack(raw).astype('float32')

                    parameters = dict(objective='binary',num_leaves=4,num_threads=4,learning_rate=.03,
                        min_data_in_leaf=1000,max_bin=63,boost_from_average=False,deterministic=True,
                        force_col_wise=True,verbosity=-1,seed=20261130)
                    trees = {}
                    models = {}
                    for kind,counts in [('raw_tree',False),('count_tree',True)]:
                        design_tree = tree_inputs(exact,counts,fitting=True)
                        fit = lgb.Dataset(design_tree,label=y[tr],init_score=offset,categorical_feature=cat_indices)
                        booster = lgb.train(parameters,fit,num_boost_round=500)
                        leaves = max(t['num_leaves'] for t in booster.dump_model()['tree_info'])
                        assert booster.current_iteration()==500 and leaves<=4
                        models[kind] = dict(columns=design_tree.shape[1],iterations=booster.current_iteration(),max_leaves=leaves)
                        trees[kind] = booster
                        del design_tree,fit
                    fitted = {kind:(w,c) for kind in kinds}
                    certificate = None
                    a = coef = None
                    del offset
                else:
                    if atypicality:
                        atypicality_bank = AtypicalityBank(X.iloc[tr])
                        block = atypicality_bank.transform(X.iloc[tr])
                        atypicality_scaler = StandardScaler().fit(block)
                        correction_design = atypicality_scaler.transform(block)
                        del block
                    elif fourier:
                        fourier_bank = FourierCorrection(X.iloc[tr])
                        correction_design = fourier_bank.training_design(X.iloc[tr])
                    else:
                        correction_design = hashed('train',tr)
                    labels = y[tr]

                    def objective(coef):
                        z = offset + correction_design @ coef
                        loss = np.mean(np.logaddexp(0,z)-labels*z)+.0005*(coef@coef)
                        gradient = correction_design.T @ (expit(z)-labels)/len(labels)+.001*coef
                        return loss, gradient

                    result = minimize(objective,np.zeros(correction_design.shape[1]),jac=True,method='L-BFGS-B',
                                      options=dict(maxiter=250,gtol=1e-7,ftol=1e-13))
                    assert result.success and np.max(np.abs(result.jac)) < 1e-6, result.message
                    correction = result.x
                    predictions[f'{PREFIX}correction_f{f}'] = correction
                    models = {correction_kind: dict(gradient_max=float(abs(result.jac).max()),iterations=int(result.nit))}
                    fitted = {'excess_risk':(w,c), correction_kind:(w,c)}
                    certificate = None
                    a = coef = None
                    del correction_design, offset
            else:
                if cpu_frequency:
                    coef, bias = np.zeros(a.shape[1]), float(logit(y[tr].mean()))
                    certificate = None
                else:
                    coef,bias,_=fit_glm(a,y[tr],elastic=True)
                    certificate=dict(summary['solver_checks'][-1])
                    release_target()
                fitted,models={},{}
                for kind in kinds:
                    extra=np.column_stack(training_blocks[kind])
                    initial_extra = None
                    if cpu_frequency and kind == 'source_frequency':
                        control, bias = fitted['interaction_te']
                        coef = control[:a.shape[1]]
                        initial_extra = np.r_[control[a.shape[1]:], np.zeros(6)]
                    w,c,proof=fit_smooth_block_logistic(a,extra,y[tr],coef,bias,10.,
                                                       backend='cpu' if cpu_frequency else 'cupy',
                                                       initial_extra=initial_extra)
                    fitted[kind]=(w,c);models[kind]=proof;release_target()
                    del extra
                    predictions[f'{PREFIX}state_f{f}_{kind}_coef']=w;predictions[f'{PREFIX}state_f{f}_{kind}_bias']=np.array([c])
            del training_blocks
            if ROUND in (53, 58, 60, 62, 63):
                predictions[f'{PREFIX}state_f{f}_excess_mean']=excess_scaler.mean_.copy()
                predictions[f'{PREFIX}state_f{f}_excess_scale']=excess_scaler.scale_.copy()
            if ROUND in (55, 57):
                predictions[f'{PREFIX}state_f{f}_ratio_mean'] = ratio_scaler.mean_.copy()
                predictions[f'{PREFIX}state_f{f}_ratio_scale'] = ratio_scaler.scale_.copy()
                predictions[f'{PREFIX}state_f{f}_ratio_maps'] = np.concatenate([values for tables in frequency_bank.maps for values in tables]).astype('float64')
                summary['source_frequency_categories'] = frequency_bank.categories
            for block,scaler in [('design',design.scaler),('smooth',smooth.scaler),('support',support_scaler),('tail',tail_scaler),('te',te_scaler)]:
                predictions[f'{PREFIX}state_f{f}_{block}_mean']=scaler.mean_.copy();predictions[f'{PREFIX}state_f{f}_{block}_scale']=scaler.scale_.copy()
            schema=dict(design_numeric=design.numeric,design_onehot_columns=design.onehot_columns,
                design_onehot_categories=[v.tolist() for v in design.onehot.categories_] if design.onehot_columns else [],smooth_knots=smooth.knots)
            fit_seconds=time.monotonic()-began;del a,b,support,tail,te,coef;recipe.training_reliability=None;recipe.last_reliability=None;release_target()
            tick=time.monotonic();queries={}
            for label,raw,ids,source in [('foldval',XX.iloc[va[:5000] if smoke_mode else va],va[:5000] if smoke_mode else va,'train'),('foldtest',TT.iloc[:5000] if smoke_mode else TT,np.arange(min(5000,len(TT)) if smoke_mode else len(TT)),'test')]:
                accum={kind:np.zeros(len(raw),dtype='float64') for kind in fitted}
                for start in range(0,len(raw),10000):
                    part=raw.iloc[start:start+10000];keys=tail_inputs[source][ids[start:start+len(part)]]
                    prepared = recipe.transform_base(part) if not use_gpu else None
                    shared_smooth = smooth.transform(part) if not use_gpu else None
                    delta = hashed(source, ids[start:start+len(part)]) @ correction if sparse_digits else None
                    if atypicality:
                        extra_design = atypicality_scaler.transform(atypicality_bank.transform(part))
                        delta = extra_design @ correction
                    if fourier:
                        extra_design = fourier_bank.transform(part)
                        delta = extra_design @ correction
                    if (atypicality or fourier) and start==0:
                        predictions[f'{PREFIX}extra_f{f}_{label}'] = extra_design[:32].copy()
                    if count_tree:
                        frame_raw = (train if source=='train' else test).iloc[ids[start:start+len(part)]]
                        tree_delta = {kind:booster.predict(tree_inputs(frame_raw,kind=='count_tree'),raw_score=True)
                                      for kind,booster in trees.items()}
                        if start==0:
                            for kind,d in tree_delta.items():
                                predictions[f'{PREFIX}delta_f{f}_{label}_{kind}'] = d[:32].copy()
                    if replay_e58 and not count_tree and start==0:
                        predictions[f'{PREFIX}delta_f{f}_{label}'] = delta[:32].copy()
                    for j in range(5):
                        frame=recipe.transform_with_response_map(part,j,prepared=prepared)
                        a=design.transform(frame);del frame
                        b=shared_smooth if not use_gpu else smooth.transform(part)
                        support=support_scaler.transform(recipe.last_reliability).astype('float32')
                        tail=tail_scaler.transform(transform_tail_features(keys,tail_maps[j],tail_priors[j])).astype('float32')
                        te=te_scaler.transform(target_bank.transform(part,j)).astype('float32')
                        query_blocks={'control':[b,support,tail], 'interaction_te':[b,support,tail,te]}
                        if ROUND in (53, 58, 60, 62, 63):
                            excess = excess_scaler.transform(excess_bank.transform(part,j)).astype('float32')
                            query_blocks['excess_risk'] = query_blocks['interaction_te'] + [excess]
                            if replay_e58:
                                query_blocks[correction_kind] = query_blocks['excess_risk']
                            if count_tree:
                                query_blocks['raw_tree'] = query_blocks['excess_risk']
                        if ROUND in (55, 57):
                            source_keys = frequency_keys[source][ids[start:start+len(part)]]
                            if start == 0 and j == 0:
                                predictions[f'{PREFIX}audit_f{f}_{label}_ratio_keys'] = source_keys[:32].astype('int64').ravel()
                            ratios = ratio_scaler.transform(frequency_bank.transform(source_keys, j))
                            query_blocks['source_frequency'] = query_blocks['interaction_te'] + [ratios]
                        for kind,(w,c) in fitted.items():
                            if not count_tree or kind=='excess_risk':
                                extra=np.column_stack(query_blocks[kind])
                                margin=a@w[:a.shape[1]]+extra@w[a.shape[1]:]+c
                            if count_tree:
                                if kind=='excess_risk':
                                    anchor_margin = margin
                                else:
                                    margin = anchor_margin + tree_delta[kind]
                            elif kind==correction_kind:
                                margin += delta
                            probability=expit(margin);assert np.isfinite(probability).all()
                            accum[kind][start:start+len(part)]+=.2*probability
                            if start==0:
                                predictions[f'{PREFIX}audit_f{f}_{label}_{kind}_map{j}']=np.column_stack([a[:32],extra[:32]])
                for kind,v in accum.items():
                    assert np.all((v>=0)&(v<=1));predictions[f'{PREFIX}{kind}_{label}_f{f}']=v.astype('float32')
                if replay_e58:
                    reference = saved[f'r53_excess_risk_{label}_f{f}'][:len(ids)]
                    error = float(np.max(np.abs(reference-accum['excess_risk'])))
                    assert error<=1e-6, ('Archived E58 prediction replay',f,label,error)
                    predictions[f'{PREFIX}excess_risk_{label}_f{f}'] = reference
                queries[label]=dict(rows=len(raw),maps=5,**({'control_error':error} if replay_e58 else {}))
            query_seconds=time.monotonic()-tick
            progress[str(f)]=dict(fit_rows=len(tr),features=909,smooth_features=150,support_features=248,tail_features=6,te_features=54,
                device='cuda:0' if use_gpu else 'cpu',models=models,baseline_certificate=certificate,fit_seconds=fit_seconds,query_seconds=query_seconds,
                inner_map_rows=[len(ft) for ft,_ in inner],inner_priors=target_bank.priors,queries=queries,state_schema=schema)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            if smoke_mode:
                peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
                limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
                seconds=300+1.5*5*(fit_seconds*559968/90000+query_seconds*439976/10000)
                host=rss+1.3*max(0,peak-rss)*559968/90000
                if replay_e58:
                    seconds = setup_seconds+300+1.3*5*(fit_seconds+query_seconds*439976/10000)
                    host = peak
                    diagnostics = dict(setup_seconds=setup_seconds)
                    gate = seconds<=10800 and host<=.8*limit
                elif cpu_frequency:
                    seconds += setup_seconds
                    diagnostics = dict(setup_seconds=setup_seconds)
                    gate = seconds<=10800 and host<=.8*limit
                else:
                    _,gpu=cp.cuda.runtime.memGetInfo()
                    core=1.3*8*559968*(models[kinds[-1]]['old_columns']+models[kinds[-1]]['new_columns']+5)
                    diagnostics = dict(gpu_core_projection=core,gpu_total_bytes=int(gpu))
                    gate = seconds<=10800 and host<=.8*limit and core<=.8*gpu
                summary.update(status='smoke_complete',resource_probe=dict(fit_rows=len(tr),query_rows=10000,full_seconds_projection=seconds,
                    baseline_rss=rss,peak_rss=peak,host_projection=host,host_limit=limit,
                    gate_passed=bool(gate),**diagnostics))
                persist();print('TARGET_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True);raise SystemExit(0)
            del recipe,design,smooth,support_scaler,tail_scaler,te_scaler,target_bank,tail_maps,tail_priors,fitted,a,b,support,tail,te,extra;release_target()
        for name in names:
            oof=np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
            predictions[name+'_oof']=oof;predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            records.append(dict(run_id=name,status='complete',hypothesis=config['experiment'],
                config=json.dumps(config),split_seed=SPLIT_SEED,encoding_seed=ENCODING_SEED,oof_auc=float(roc_auc_score(y,oof)),
                fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),prediction_keys=name+'_oof,'+name+'_test'))
        persist();return
    if ROUND in (44,48):
        import ctypes,resource
        smoke_mode=os.environ.get('FRAUD_SMOKE')=='1';names=[PREFIX+'control_matched',PREFIX+'tail_matched']
        if ROUND==48:names += [PREFIX+'control_countmatched',PREFIX+'tail_countmatched']
        summary.update(planned_experiments=['E50 surviving amount tail1/tail2 bundle'],token_tail_config=dict(tokenizer_revision=revision,fields=['amount_usd'],tails=[1,2],new_columns=6,support_columns=248,semantic_features=909,smooth_columns=150,new_l2_multiplier=10,
            inference='Mean scored probabilities over5 retained inner maps; all248 existing support channels retained; upstream non-response encoders remain full-fit'),folds=0 if smoke_mode else 5,reference_folds=5)
        if ROUND==48:
            summary['planned_experiments']=['E54 fixed effective-map-size inference, same fitted cumulative control/tail coefficients']
            summary['count_matching_config']=dict(reference='mean training rows of five inner response maps',scale_both_successes_and_counts=True,priors='full outer-fit prior retained',policies=['five_map_probability_mean','one_full_map_count_scaled'],upstream_non_response_encoders='unchanged full outer fit',coefficients_and_scalers_exported=True)
        def release_tail():
            gc.collect();cp.cuda.runtime.deviceSynchronize();cp.get_default_memory_pool().free_all_blocks();cp.get_default_pinned_memory_pool().free_all_blocks();torch.cuda.empty_cache();ctypes.CDLL('libc.so.6').malloc_trim(0)
        progress=summary.setdefault('c1_progress',{})
        for f,(outer_tr,va) in enumerate(folds):
            tr=train_test_split(outer_tr,train_size=90000,stratify=y[outer_tr],random_state=20261115)[0] if smoke_mode else outer_tr
            release_tail();started=time.monotonic();rss=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024
            recipe=Bank(ALL_PACKS,ENCODING_SEED);frame=recipe.fit_transform(XX.iloc[tr],y[tr]);assert frame.shape[1]==909
            design=Design();a=design.fit_transform(frame);del frame
            smooth=SmoothInteractionBank();b=smooth.fit_transform(XX.iloc[tr]);assert b.shape[1]==150
            support_scaler=StandardScaler().fit(recipe.training_reliability);support=support_scaler.transform(recipe.training_reliability).astype('float32')
            inner=list(KFold(5,shuffle=True,random_state=ENCODING_SEED).split(tr))
            tail,tail_maps,tail_priors=crossfit_tail_features(tail_inputs['train'][tr],y[tr],inner)
            tail_scaler=StandardScaler().fit(tail);tail=tail_scaler.transform(tail).astype('float32');assert tail.shape==(len(tr),6)
            coef,bias,_=fit_glm(a,y[tr],elastic=True);certificate=dict(summary['solver_checks'][-1]);release_tail()
            fitted,models={},{}
            for kind,extra in [('control',np.column_stack([b,support])),('tail',np.column_stack([b,support,tail]))]:
                weights,intercept,metadata=fit_smooth_block_logistic(a,extra,y[tr],coef,bias,10.,backend='cupy');fitted[kind]=(weights,intercept);models[kind]=metadata;release_tail()
            if ROUND==48:
                reference_rows=float(np.mean([len(ft) for ft,_ in inner]));count_maps=rescale_response_maps(recipe.response_maps,reference_rows,len(tr))
                full_tail={j:Bank.aggregate(pd.Series(tail_inputs['train'][tr,j]),y[tr]) for j in range(2)}
                count_tail=list(rescale_response_maps(full_tail,reference_rows,len(tr)).values())
                for kind,(weights,intercept) in fitted.items():
                    predictions[f'{PREFIX}state_f{f}_{kind}_coefficients']=weights
                    predictions[f'{PREFIX}state_f{f}_{kind}_intercept']=np.array([intercept],dtype='float64')
                for block,scaler in [('design',design.scaler),('smooth',smooth.scaler),('support',support_scaler),('tail',tail_scaler)]:
                    predictions[f'{PREFIX}state_f{f}_{block}_mean']=scaler.mean_.copy();predictions[f'{PREFIX}state_f{f}_{block}_scale']=scaler.scale_.copy()
                state_schema=dict(design_numeric=design.numeric,design_onehot_columns=design.onehot_columns,design_onehot_categories=[v.tolist() for v in design.onehot.categories_] if design.onehot_columns else [],smooth_knots=smooth.knots,reference_rows=reference_rows,map_rows=len(tr),count_ratio=reference_rows/len(tr))
            fit_seconds=time.monotonic()-started;del a,b,support,tail,extra,coef;recipe.training_reliability=None;recipe.last_reliability=None;release_tail()
            query_started=time.monotonic();query_proofs={};policy_seconds={'matched':0.,'countmatched':0.};support_max={'matched':0.,'countmatched':0.}
            for label,raw,ids,source in [('foldval',XX.iloc[va[:5000] if smoke_mode else va],va[:5000] if smoke_mode else va,'train'),('foldtest',TT.iloc[:5000] if smoke_mode else TT,np.arange(min(5000,len(TT)) if smoke_mode else len(TT)),'test')]:
                accum={k:np.zeros(len(raw),dtype='float64') for k in names}
                for start in range(0,len(raw),10000):
                    part=raw.iloc[start:start+10000];keys=tail_inputs[source][ids[start:start+len(part)]]
                    for j in (list(range(5))+([-1] if ROUND==48 else [])):
                        tick=time.monotonic();policy='matched' if j>=0 else 'countmatched'
                        if j>=0:frame=recipe.transform_with_response_map(part,j)
                        else:
                            original_maps=recipe.response_maps
                            try:
                                recipe.response_maps=count_maps;frame=recipe.transform(part)
                            finally:recipe.response_maps=original_maps
                        a=design.transform(frame);del frame
                        b=smooth.transform(part);support=support_scaler.transform(recipe.last_reliability).astype('float32')
                        tail=tail_scaler.transform(transform_tail_features(keys,tail_maps[j] if j>=0 else count_tail,tail_priors[j] if j>=0 else recipe.prior)).astype('float32')
                        support_max[policy]=max(support_max[policy],float(np.max(abs(support))))
                        for kind,(weights,intercept) in fitted.items():
                            extra=np.column_stack([b,support]) if kind=='control' else np.column_stack([b,support,tail])
                            v=expit(a@weights[:a.shape[1]]+extra@weights[a.shape[1]:]+intercept);assert np.isfinite(v).all()
                            accum[PREFIX+kind+'_'+policy][start:start+len(part)]+=(.2 if j>=0 else 1.)*v
                        policy_seconds[policy]+=time.monotonic()-tick
                for name in names:
                    v=accum[name];assert np.all((v>=0)&(v<=1))
                    predictions[f'{name}_{label}_f{f}']=v.astype('float32')
                query_proofs[label]=dict(rows=len(raw),maps=5,tail_columns=6)
            query_seconds=time.monotonic()-query_started
            progress[str(f)]=dict(fit_rows=len(tr),features=909,smooth_features=150,support_features=248,tail_features=6,device='cuda:0',baseline_certificate=certificate,models=models,fit_seconds=fit_seconds,query_seconds=query_seconds,queries=query_proofs,
                inner_map_rows=[len(ft) for ft,_ in inner],inner_priors=tail_priors)
            if ROUND==48:
                progress[str(f)].update(count_matching_state=state_schema,query_policy_seconds=policy_seconds,maximum_absolute_standardized_support=support_max,query_policies=summary['count_matching_config']['policies'])
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            if smoke_mode:
                peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024;limit=int(Path('/sys/fs/cgroup/memory.max').read_text());_,gpu=cp.cuda.runtime.memGetInfo()
                seconds=300+1.5*5*(fit_seconds*559968/90000+query_seconds*439976/10000);host=rss+1.3*max(0,peak-rss)*559968/90000;core=1.3*8*559968*(models['tail']['old_columns']+models['tail']['new_columns']+5)
                summary.update(status='smoke_complete',resource_probe=dict(fit_rows=90000,query_rows=10000,full_seconds_projection=seconds,baseline_rss=rss,peak_rss=peak,host_projection=host,host_limit=limit,gpu_core_projection=core,gpu_total_bytes=int(gpu),gate_passed=seconds<=10800 and host<=.8*limit and core<=.8*gpu))
                if ROUND==48:summary['resource_probe']['per_policy_inference_projection']={k:300+1.5*5*(fit_seconds*559968/90000+v*439976/10000) for k,v in policy_seconds.items()}
                persist();print('TAIL_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True);raise SystemExit(0)
            del recipe,design,smooth,support_scaler,tail_scaler,tail_maps,fitted,tail_priors,a,b,support,tail,extra;release_tail()
        for name in names:
            oof=np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
            predictions[name+'_oof']=oof;predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            scores=[float(roc_auc_score(y[va],oof[va])) for _,va in folds]
            records.append(dict(run_id=name,status='complete',hypothesis='E54 same-fit effective map-size correction' if ROUND==48 else 'E50 cumulative matched-map amount-token tails',config=json.dumps(summary.get('count_matching_config',summary['token_tail_config'])),split_seed=42,encoding_seed=ENCODING_SEED,oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps(scores),prediction_keys=name+'_oof,'+name+'_test'))
        persist();return
    if ROUND == 40:
        # E46 resource measurement only: no sampled AUC and no candidate export.
        assert os.environ.get('FRAUD_SMOKE')=='1', 'Review the measured E46 gate before implementing full CV'
        signal.alarm(1800)
        import lightgbm as lgb,resource
        sample=train_test_split(folds[0][0],train_size=90000,stratify=y[folds[0][0]],random_state=20261115)[0]
        rss=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024
        began=time.monotonic();recipe=Bank(ALL_PACKS,ENCODING_SEED);frame=recipe.fit_transform(XX.iloc[sample],y[sample])
        assert frame.shape[1]==909
        design=Design();a=design.fit_transform(frame);del frame
        smooth=SmoothInteractionBank();b=smooth.fit_transform(XX.iloc[sample]);assert b.shape[1]==150
        coefficient,intercept,_=fit_glm(a,y[sample],elastic=True);certificate=dict(summary['solver_checks'][-1])
        offset=a@coefficient+intercept;matrix=np.column_stack([a,b]).astype('float32');del a,b
        prepare_seconds=time.monotonic()-began
        params=dict(objective='binary',metric='None',num_leaves=3,max_depth=-1,learning_rate=.03,min_data_in_leaf=200,lambda_l2=30.,
            feature_fraction=1.,bagging_fraction=.85,bagging_freq=1,max_bin=127,num_threads=2,seed=20261115,deterministic=True,force_col_wise=True,verbosity=-1)
        began=time.monotonic();dataset=lgb.Dataset(matrix,label=y[sample],init_score=offset,free_raw_data=True)
        booster=lgb.train(params,dataset,num_boost_round=500);boost_seconds=time.monotonic()-began
        assert booster.current_iteration()==500 and matrix.shape[1]==1219
        del matrix,dataset,offset;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        began=time.monotonic();checks=[]
        for label,raw in [('heldout',XX.iloc[folds[0][1][:5000]]),('test',TT.iloc[:5000])]:
            a=design.transform(recipe.transform(raw));b=smooth.transform(raw)
            v=expit(a@coefficient+intercept+booster.predict(np.column_stack([a,b]),raw_score=True,num_threads=2))
            assert np.isfinite(v).all() and np.all((v>=0)&(v<=1))
            checks.append(dict(partition=label,rows=len(v),minimum=float(v.min()),maximum=float(v.max())))
            del a,b,v
        query_seconds=time.monotonic()-began
        # Two fit stages per outer fold:85% inner training then100% refit.
        # Worst-case2000 rounds, fixed before the throughput measurement.
        seconds=300+1.5*5*(1.85*559968/90000*(prepare_seconds+4*boost_seconds)+4*439976/10000*query_seconds)
        peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024;limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
        host=rss+1.3*max(0,peak-rss)*559968/90000
        summary.update(status='smoke_complete',feature_release='C2',planned_experiments=['E46 independent three-leaf boosted anchor'],
            e46_config=dict(params=params,probe_rounds=500,full_max_rounds=2000,inner_fraction=.85,inner_patience=100,semantic_features=909,smooth_features=150,design_columns=1219),
            resource_probe=dict(fit_rows=90000,prepare_seconds=prepare_seconds,boost_seconds=boost_seconds,query_seconds=query_seconds,full_seconds_projection=seconds,maximum_full_seconds=7200,
                baseline_rss=rss,peak_rss=peak,host_projection=host,host_limit=limit,gate_passed=seconds<=7200 and host<=.8*limit,teacher_certificate=certificate,query_checks=checks,
                note='Measured500 fixed rounds; no AUC selection. Full projection covers all5 outer folds, inner stopping and full outer refit at the2000-round cap.'))
        persist();print('E46_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True)
        raise SystemExit(0)
    if ROUND == 38:
        import ctypes
        smoke_mode=os.environ.get('FRAUD_SMOKE')=='1'
        names=[PREFIX+k for k in ['control_full','control_matched','support_full','support_matched']]
        summary.update(response_support_config=dict(keys=len(registry),support_columns=2*len(registry),semantic_features=909,smooth_columns=150,
            smoothing=50,uncertainty='sqrt(p50*(1-p50)/(n+51))',added_l2_multiplier=10,outer_folds=5,outer_seed=42,
            matched_policy='Average scored probabilities over5 retained label-excluding response maps; upstream other encoders remain full-fit'),
            planned_experiments=['E40 cumulative response reliability','E32 matched response-map inference'],folds=0 if smoke_mode else 5,reference_folds=5)
        progress=summary.setdefault('c1_progress',{})
        def release_support(stage):
            gc.collect();cp.cuda.runtime.deviceSynchronize();cp.get_default_memory_pool().free_all_blocks();cp.get_default_pinned_memory_pool().free_all_blocks()
            torch.cuda.empty_cache();ctypes.CDLL('libc.so.6').malloc_trim(0)
            print('SUPPORT_MEMORY',stage,Path('/proc/self/status').read_text().split('VmRSS:')[1].splitlines()[0].strip(),flush=True)
        for f,(outer_tr,va) in enumerate(folds):
            tr=train_test_split(outer_tr,train_size=90000,stratify=y[outer_tr],random_state=20261113)[0] if smoke_mode else outer_tr
            started=time.monotonic();release_support(str(f)+'_start')
            import resource
            baseline_rss=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])*1024
            recipe=Bank(ALL_PACKS,ENCODING_SEED);frame=recipe.fit_transform(XX.iloc[tr],y[tr]);assert frame.shape[1]==909
            assert len(recipe.response_inner_maps)==5 and all(set(m)==set(registry) for m in recipe.response_inner_maps)
            design=Design();a=design.fit_transform(frame);del frame
            smooth=SmoothInteractionBank();b=smooth.fit_transform(XX.iloc[tr]);assert b.shape[1]==150
            support_scaler=StandardScaler().fit(recipe.training_reliability)
            support=support_scaler.transform(recipe.training_reliability).astype('float32')
            assert support.shape==(len(tr),2*len(registry))
            coef,bias,_=fit_glm(a,y[tr],elastic=True);certificate=dict(summary['solver_checks'][-1]);release_support(str(f)+'_baseline')
            fitted,models={},{}
            for kind,extra in [('control',b),('support',np.column_stack([b,support]))]:
                weights,intercept,meta=fit_smooth_block_logistic(a,extra,y[tr],coef,bias,10.,backend='cupy')
                fitted[kind]=(weights,intercept);models[kind]=meta;release_support(str(f)+'_'+kind)
            fit_seconds=time.monotonic()-started
            del a,b,extra,support,coef;recipe.training_reliability=None;recipe.last_reliability=None;release_support(str(f)+'_queries')
            queries=[('foldval',XX.iloc[va[:5000] if smoke_mode else va]),('foldtest',TT.iloc[:5000] if smoke_mode else TT)]
            query_started=time.monotonic();diagnostics={}
            for label,raw in queries:
                values={name:np.zeros(len(raw),dtype='float64') for name in names};counts={str(j):0 for j in range(-1,5)}
                for start in range(0,len(raw),10000):
                    part=raw.iloc[start:start+10000]
                    for j in range(-1,5):
                        frame=recipe.transform(part) if j==-1 else recipe.transform_with_response_map(part,j)
                        a=design.transform(frame);del frame
                        b=smooth.transform(part);reliable=support_scaler.transform(recipe.last_reliability).astype('float32')
                        counts[str(j)]+=int(np.sum(recipe.last_reliability[:,::2]==0))
                        for kind,(weights,intercept) in fitted.items():
                            extra=b if kind=='control' else np.column_stack([b,reliable])
                            probability=expit(a@weights[:a.shape[1]]+extra@weights[a.shape[1]:]+intercept)
                            assert np.isfinite(probability).all()
                            name=PREFIX+kind+('_full' if j==-1 else '_matched')
                            values[name][start:start+len(part)]+=probability*(1 if j==-1 else .2)
                    del a,b,extra,reliable
                for name in names:
                    assert np.all((values[name]>=0)&(values[name]<=1))
                    predictions[f'{name}_{label}_f{f}']=values[name].astype('float32')
                diagnostics[label]=dict(rows=len(raw),response_cells=len(raw)*len(registry),unmatched_cells=counts)
            query_seconds=time.monotonic()-query_started
            progress[str(f)]=dict(features=909,interaction_features=150,support_features=2*len(registry),fit_rows=len(tr),device='cuda:0',
                baseline_certificate=certificate,models=models,fit_seconds=fit_seconds,query_seconds=query_seconds,query_diagnostics=diagnostics,
                response_maps=[dict(keys=len(m),training_rows=len(tr)-len(v)) for m,(_,v) in zip(recipe.response_inner_maps,KFold(5,shuffle=True,random_state=ENCODING_SEED).split(tr))])
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            if smoke_mode:
                _,total=cp.cuda.runtime.memGetInfo()
                projected=300+1.5*5*(fit_seconds*559968/len(tr)+query_seconds*(139992+299984)/10000)
                memory=1.3*8*559968*(models['support']['old_columns']+models['support']['new_columns']+5)
                peak_rss=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
                host_projection=baseline_rss+1.3*max(0,peak_rss-baseline_rss)*559968/len(tr)
                host_limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
                summary.update(status='smoke_complete',resource_probe=dict(fit_rows=len(tr),query_rows=10000,full_seconds_projection=projected,full_core_memory_projection=memory,gpu_total_bytes=int(total),baseline_rss=baseline_rss,peak_rss=peak_rss,host_projection=host_projection,host_limit=host_limit,
                    gate_passed=projected<=10800 and memory<=.8*total and host_projection<=.8*host_limit,cuda_verified=True,all_query_paths_finite=True))
                persist();print('SUPPORT_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True);raise SystemExit(0)
            del recipe,design,smooth,fitted,weights,support_scaler;release_support(str(f)+'_done')
        for name in names:
            oof=np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
            assert np.isfinite(oof).all();predictions[name+'_oof']=oof
            predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            records.append(dict(run_id=name,status='complete',hypothesis='E40/E32 retained C2+smooth; response support and matched-map inference',split_seed=42,cv='stratified5fold42; outer-excluded preprocessing',oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),execution='Kaggle GPU',prediction_keys=name+'_oof,'+name+'_test'))
        persist();return
    if ROUND == 35:
        import ctypes
        parents = []
        for p in Path('/kaggle/input').rglob('summary.json'):
            info = json.loads(p.read_text())
            if info.get('round') == 33:
                parents.append((p, info))
        assert len(parents) == 1
        parent_path, parent = parents[0]
        parent_archive = parent_path.with_name('predictions.npz')
        assert parent['status'] == 'complete' and parent['code_sha256'] == '773c68c7701b016ea3b64aacaceb4092ce62ca5909e3089f7eaf1a88d48e329d'
        assert parent['fingerprints'] == fingerprints and parent['fold_sha256'] == summary['fold_sha256']
        assert parent['versions'] == versions and len(parent['c1_progress']) == 5
        archive_sha = digest(parent_archive)
        assert archive_sha == os.environ['FRAUD_CLEANLAB_PARENT_ARCHIVE_SHA256']
        saved = np.load(parent_archive, allow_pickle=False)
        for key in ['train_id','test_id','target','fold']:
            assert np.array_equal(saved[key], predictions[key])
        config = dict(parent_round=33, parent_code_sha256=parent['code_sha256'],
            parent_archive_sha256=archive_sha, outer_seed=42, outer_folds=5,
            positive_rows_preserved=True, negative_prune_cap=.02, quality_floor=.25,
            semantic_features=909, smooth_features=150, smooth_l2_multiplier=10.,
            teachers_reused_without_refitting=True, target_relabeling=False)
        summary.update(negative_cleanlab_config=config, planned_experiments=['E43 negative-only Cleanlab pruning and combined quality weighting'],
            validation='Same five stratified outer folds; reuse verified parent inner OOF; retain every observed fraud; untouched evaluation labels')
        names = [PREFIX+'negative_pruned', PREFIX+'negative_weighted']
        progress = summary.setdefault('c1_progress', {})

        def release_negative(stage):
            gc.collect(); cp.cuda.runtime.deviceSynchronize()
            cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()
            torch.cuda.empty_cache(); ctypes.CDLL('libc.so.6').malloc_trim(0)
            print('NEGATIVE_CLEANLAB_MEMORY', stage, Path('/proc/self/status').read_text().split('VmRSS:')[1].splitlines()[0].strip(), flush=True)

        for f,(tr,va) in enumerate(folds):
            began = time.monotonic()
            assert np.array_equal(saved[f'cleanlab_train_index_f{f}'],tr)
            assert len(parent['c1_progress'][str(f)]['inner_folds']) == 3
            policy = negative_cleanlab_policy(y[tr], saved[f'cleanlab_quality_f{f}'], saved[f'cleanlab_pruned_f{f}'])
            ids = tr[policy['keep']]
            for key in ['removed','restored','weighted']:
                predictions[f'negative_cleanlab_{key}_f{f}'] = policy[key]
            release_negative(f'{f}_preprocess_begin')
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[ids],y[ids]);assert frame.shape[1] == 909
            design = Design();a = design.fit_transform(frame);del frame
            smooth = SmoothInteractionBank();b = smooth.fit_transform(XX.iloc[ids]);assert b.shape[1] == 150
            coef,bias,_ = fit_glm(a,y[ids],elastic=True)
            cert = dict(summary['solver_checks'][-1]);release_negative(f'{f}_preprocess_done')
            fitted, model_meta = {}, {}
            for name, weight_key in zip(names,['restored','weighted']):
                weights,intercept,meta = fit_smooth_block_logistic(a,b,y[ids],coef,bias,10.,backend='cupy',sample_weight=policy[weight_key][policy['keep']])
                meta.update(semantic_features=909,extra_features=150,preprocessing_fit_rows=len(ids),baseline_certificate=cert,
                    coefficient_sha256=hashlib.sha256(weights.tobytes()).hexdigest())
                fitted[name]=(weights,intercept);model_meta[name]=meta;release_negative(name+'_done')
            del a,b,coef;gc.collect()
            for kind,raw in [('foldval',XX.iloc[va]),('foldtest',TT)]:
                values = {name: np.empty(len(raw),dtype='float32') for name in names}
                for start in range(0,len(raw),10000):
                    part = raw.iloc[start:start+10000]
                    a = design.transform(recipe.transform(part));b = smooth.transform(part)
                    for name,(weights,intercept) in fitted.items():
                        values[name][start:start+len(part)] = expit(a@weights[:a.shape[1]]+b@weights[a.shape[1]:]+intercept)
                for name in names:
                    assert np.isfinite(values[name]).all() and np.all((values[name]>=0)&(values[name]<=1))
                    predictions[f'{name}_{kind}_f{f}'] = values[name]
                del a,b
            progress[str(f)] = dict(features=909,interaction_features=150,fit_rows=len(ids),outer_training_rows=len(tr),device='cuda:0',
                models=model_meta,quality_diagnostics=policy['metadata'],parent_fold=f,seconds=time.monotonic()-began)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            del recipe,design,smooth,fitted,weights,policy;release_negative(f'{f}_done')
        for name in names:
            oof = np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va] = predictions[f'{name}_foldval_f{f}']
            assert np.isfinite(oof).all()
            predictions[name+'_oof'] = oof
            predictions[name+'_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            records.append(dict(run_id=name,status='complete',hypothesis='E43 preserve all fraud labels; negative-only Cleanlab pruning with optional quality weighting',
                config=json.dumps(dict(config,member=name)),split_seed=42,cv='Outer stratified5fold42; saved fully inner-isolated Cleanlab quality',
                oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),
                fingerprints=json.dumps(fingerprints),versions=json.dumps(versions),execution='Kaggle GPU',prediction_keys=name+'_oof,'+name+'_test'))
        persist();return
    if ROUND == 33:
        smoke_mode = os.environ.get('FRAUD_SMOKE') == '1'
        config = dict(package='cleanlab==2.9.0', outer_folds=5, outer_seed=42,
            inner_folds=3, inner_seed=20261112, teacher_elastic_weight=.5,
            semantic_features=909, smooth_features=150, smooth_l2_multiplier=10.,
            quality_floor=.25, adjust_pred_probs=True, frac_noise=.25, prune_cap=.02,
            no_relabeling=True, probe_rows=90000, time_gate_seconds=10800,
            memory_fraction=.8, probe_limit_seconds=2400)
        summary.update(planned_experiments=['E42 nested Cleanlab weighting and capped pruning'],
            cleanlab_config=config,
            validation='Five stratified seed42 outer folds; fresh three-fold teacher OOF inside each outer training partition; untouched outer labels',
            folds=0 if smoke_mode else 5, reference_folds=5)
        names = [PREFIX+'smooth_control', PREFIX+'cleanlab_weighted', PREFIX+'cleanlab_pruned']
        progress = summary.setdefault('c1_progress', {})

        def cleanlab_memory(stage):
            import ctypes
            gc.collect()
            cp.cuda.runtime.deviceSynchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
            ctypes.CDLL('libc.so.6').malloc_trim(0)
            usage = {}
            for key, path in [('cgroup_current', '/sys/fs/cgroup/memory.current'),
                              ('cgroup_limit', '/sys/fs/cgroup/memory.max')]:
                if Path(path).exists():
                    usage[key] = Path(path).read_text().strip()
            usage['rss_kb'] = next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
            usage['gpu_free_bytes'] = int(cp.cuda.runtime.memGetInfo()[0])
            print('CLEANLAB_MEMORY', stage, json.dumps(usage), flush=True)

        def prepare_cleanlab(ids):
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[ids], y[ids])
            assert frame.shape[1] == 909
            design = Design(); a = design.fit_transform(frame); del frame
            smooth = SmoothInteractionBank(); b = smooth.fit_transform(XX.iloc[ids])
            assert b.shape[1] == 150 and a.shape[1]+b.shape[1] <= 1536
            coef, bias, _ = fit_glm(a, y[ids], elastic=True)
            cert = dict(summary['solver_checks'][-1])
            cp.get_default_memory_pool().free_all_blocks(); torch.cuda.empty_cache()
            return recipe, design, smooth, a, b, coef, bias, cert

        def cleanlab_predict(raw, recipe, design, smooth, weights, intercept, elastic=None):
            values = np.empty(len(raw), dtype='float32')
            for start in range(0,len(raw),10000):
                part = raw.iloc[start:start+10000]
                a = design.transform(recipe.transform(part)); b = smooth.transform(part)
                probability = expit(a@weights[:a.shape[1]] + b@weights[a.shape[1]:] + intercept)
                if elastic is not None:
                    coefficient, bias = elastic
                    probability = .5*probability + .5*expit(a@coefficient+bias)
                assert np.isfinite(probability).all() and np.all((probability>=0)&(probability<=1))
                values[start:start+len(part)] = probability
            return values

        for f,(outer_tr,va) in enumerate(folds):
            if str(f) in progress:
                continue
            if smoke_mode:
                tr,_ = train_test_split(outer_tr,train_size=90000,stratify=y[outer_tr],random_state=20261112)
            else:
                tr = outer_tr
            began = time.monotonic()
            inner_fold = np.full(len(tr),-1,dtype='int8')
            teacher = np.full(len(tr),np.nan,dtype='float32')
            inner_meta = []
            saved_inner = summary.get('cleanlab_inner_progress', {}).get(str(f), [])
            if saved_inner:
                assert not smoke_mode and 0 < len(saved_inner) <= 3, 'Invalid saved inner teacher set'
                assert np.array_equal(predictions[f'cleanlab_train_index_f{f}'], tr)
                inner_fold = predictions[f'cleanlab_inner_fold_f{f}'].copy()
                teacher = predictions[f'cleanlab_teacher_p_f{f}'].copy()
                present = inner_fold >= 0
                assert np.isfinite(teacher[present]).all() and np.all((teacher[present] >= 0) & (teacher[present] <= 1))
                assert np.isnan(teacher[~present]).all()
                inner_meta = list(saved_inner)
            predictions[f'cleanlab_train_index_f{f}'] = tr.astype('int64')
            inner_splits = StratifiedKFold(3,shuffle=True,random_state=20261112+f)
            for j,(it,iv) in enumerate(inner_splits.split(tr,y[tr])):
                if j < len(saved_inner):
                    assert np.array_equal(np.flatnonzero(inner_fold == j), iv)
                    assert inner_meta[j]['fit_rows'] == len(it) and inner_meta[j]['query_rows'] == len(iv)
                    continue
                cleanlab_memory(f'{f}_inner_{j}_begin')
                started = time.monotonic(); fit_ids = tr[it]
                recipe,design,smooth,a,b,coef,bias,cert = prepare_cleanlab(fit_ids)
                weights,intercept,meta = fit_smooth_block_logistic(a,b,y[fit_ids],coef,bias,10.,backend='cupy')
                del a,b; gc.collect();cp.get_default_memory_pool().free_all_blocks()
                teacher[iv] = cleanlab_predict(XX.iloc[tr[iv]],recipe,design,smooth,weights,intercept,elastic=(coef,bias))
                inner_fold[iv] = j
                evidence = dict(inner_fold=j,fit_rows=len(it),query_rows=len(iv),
                    semantic_features=909,extra_features=150,baseline_certificate=cert,
                    joint_certificate=meta,seconds=time.monotonic()-started)
                inner_meta.append(evidence)
                predictions[f'cleanlab_inner_fold_f{f}'] = inner_fold
                predictions[f'cleanlab_teacher_p_f{f}'] = teacher
                summary.setdefault('cleanlab_inner_progress', {})[str(f)] = inner_meta
                persist();print('CLEANLAB_INNER_COMPLETE',f,j,json.dumps(evidence),flush=True)
                del recipe,design,smooth,coef,weights
                gc.collect();cp.get_default_memory_pool().free_all_blocks()
            assert np.isfinite(teacher).all() and np.all(inner_fold>=0)
            policy = cleanlab_training_policy(y[tr],teacher)
            for key in ['quality','weight','raw_issues','pruned','restored_weight']:
                predictions[f'cleanlab_{key}_f{f}'] = policy[key]
            queries = [('probequery',XX.iloc[tr[:128]])] if smoke_mode else [('foldval',XX.iloc[va]),('foldtest',TT)]
            model_meta = {}
            saved_student = summary.get('cleanlab_student_progress', {})
            if not smoke_mode and saved_student.get('fold') == f:
                model_meta = dict(saved_student['models'])
                assert set(model_meta) == set(names[:2])
                for name in names[:2]:
                    assert model_meta[name]['max_kkt_residual'] < 1e-5
                    for kind,raw in queries:
                        values = predictions[f'{name}_{kind}_f{f}']
                        assert len(values) == len(raw) and np.isfinite(values).all() and np.all((values>=0)&(values<=1))
                dimensions = (model_meta[names[0]]['old_columns'],150)
                print('CLEANLAB_RESUME_STUDENTS',f,json.dumps(names[:2]),flush=True)
            else:
                cleanlab_memory(f'{f}_full_preprocess_begin')
                recipe,design,smooth,a,b,coef,bias,cert = prepare_cleanlab(tr)
                cleanlab_memory(f'{f}_full_preprocess_done')
                dimensions = (a.shape[1],b.shape[1])
                fitted = {}
                for name,row_weight in [(names[0],None),(names[1],policy['weight'])]:
                    cleanlab_memory(name+'_begin')
                    weights,intercept,meta = fit_smooth_block_logistic(a,b,y[tr],coef,bias,10.,backend='cupy',sample_weight=row_weight)
                    meta.update(semantic_features=909,extra_features=150,preprocessing_fit_rows=len(tr),baseline_certificate=cert,
                        coefficient_sha256=hashlib.sha256(weights.tobytes()).hexdigest())
                    fitted[name]=(weights,intercept);model_meta[name]=meta
                    cleanlab_memory(name+'_done')
                del a,b,coef;gc.collect()
                for kind,raw in queries:
                    for name,(weights,intercept) in fitted.items():
                        predictions[f'{name}_{kind}_f{f}'] = cleanlab_predict(raw,recipe,design,smooth,weights,intercept)
                del recipe,design,smooth,fitted;gc.collect()
                cleanlab_memory(f'{f}_full_predictions_done')
                summary['cleanlab_student_progress'] = dict(fold=f, models=model_meta)
                persist()
            cleanlab_memory(f'{f}_pruned_preprocess_begin')
            kept = policy['pruned']==0; kept_ids = tr[kept]
            recipe,design,smooth,a,b,coef,bias,cert = prepare_cleanlab(kept_ids)
            cleanlab_memory(f'{f}_pruned_preprocess_done')
            weights,intercept,meta = fit_smooth_block_logistic(a,b,y[kept_ids],coef,bias,10.,backend='cupy',sample_weight=policy['restored_weight'][kept])
            meta.update(semantic_features=909,extra_features=150,preprocessing_fit_rows=len(kept_ids),baseline_certificate=cert,
                coefficient_sha256=hashlib.sha256(weights.tobytes()).hexdigest())
            model_meta[names[2]]=meta;del a,b,coef;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            for kind,raw in queries:
                predictions[f'{names[2]}_{kind}_f{f}'] = cleanlab_predict(raw,recipe,design,smooth,weights,intercept)
            progress[str(f)]=dict(features=909,interaction_features=150,fit_rows=len(tr),device='cuda:0',
                inner_folds=inner_meta,quality_diagnostics=policy['metadata'],models=model_meta,
                seconds=time.monotonic()-began)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            del recipe,design,smooth,weights,policy;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            if smoke_mode:
                _,total=cp.cuda.runtime.memGetInfo()
                projected=300+1.5*5*559968/len(tr)*progress[str(f)]['seconds']
                memory=1.3*8*559968*(sum(dimensions)+5)
                summary.update(status='smoke_complete',resource_probe=dict(fit_rows=len(tr),inner_folds=3,
                    base_columns=dimensions[0],extra_columns=dimensions[1],semantic_features=909,
                    cuda_verified=True,finite_inference_verified=True,full_seconds_projection=projected,
                    full_core_memory_projection=memory,gpu_total_bytes=int(total),
                    gate_passed=projected<=10800 and memory<=.8*total,
                    limitation='Non-AUC nested pipeline resource probe; time projection assumes approximate row scaling.'))
                persist();print('CLEANLAB_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True)
                raise SystemExit(0)
        for name in names:
            oof=np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
            assert np.isfinite(oof).all()
            predictions[name+'_oof']=oof
            predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            records.append(dict(run_id=name,status='complete',hypothesis='E42 nested Cleanlab weighting/pruning on cumulative C2 plus smooth interactions',
                config=json.dumps(dict(config,member=name)),split_seed=42,
                oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),
                prediction_keys=name+'_oof,'+name+'_test',execution='Kaggle GPU'))
        persist();return
    if ROUND == 31 and os.environ.get('FRAUD_SMOKE') != '1':
        summary.update(planned_experiments=['E39 cumulative smooth interaction five-fold'],
            validation='Five stratified outer seed42 folds; all actual-fit maps and spline bases exclude scored labels; fixed convex objectives, no stopping selection',
            smooth_config=dict(pairs=[list(p) for p in SmoothInteractionBank.pairs], auth_risk=True,
                quantile_knots=4, degree=3, l2_multipliers=[1., 10.], old_C=.02,
                old_l1_ratio=.5, semantic_features=909, new_l2='multiplier * 25 / actual fit rows'))
        progress = summary.setdefault('c1_progress', {})
        names = [PREFIX+'elastic_control', PREFIX+'smooth_l2x1', PREFIX+'smooth_l2x10']
        for f, (tr, va) in enumerate(folds):
            if str(f) in progress:
                continue
            began = time.monotonic()
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[tr], y[tr])
            assert frame.shape[1] == 909
            design = Design()
            a = design.fit_transform(frame)
            del frame
            interactions = SmoothInteractionBank()
            b = interactions.fit_transform(XX.iloc[tr])
            assert a.shape[1] + b.shape[1] <= 1536
            coefficient, bias, _ = fit_glm(a, y[tr], elastic=True)
            baseline_certificate = dict(summary['solver_checks'][-1])
            models = {names[0]: (coefficient, bias)}
            metadata = {}
            cp.get_default_memory_pool().free_all_blocks()
            for multiplier, name in zip((1., 10.), names[1:]):
                weights, intercept, meta = fit_smooth_block_logistic(
                    a, b, y[tr], coefficient, bias, multiplier, backend='cupy')
                meta['coefficient_sha256'] = hashlib.sha256(weights.tobytes()).hexdigest()
                models[name], metadata[name] = (weights, intercept), meta
                cp.get_default_memory_pool().free_all_blocks()
            base_width = a.shape[1]
            del a, b, coefficient
            gc.collect()
            for kind, raw in [('foldval', XX.iloc[va]), ('foldtest', TT)]:
                output = {name: np.empty(len(raw), dtype='float32') for name in names}
                for start in range(0, len(raw), 50000):
                    part = raw.iloc[start:start+50000]
                    u = design.transform(recipe.transform(part))
                    v = interactions.transform(part)
                    for name, (weights, intercept) in models.items():
                        z = u @ weights[:base_width] + intercept
                        if name != names[0]:
                            z += v @ weights[base_width:]
                        probability = expit(z).astype('float32')
                        assert np.isfinite(probability).all()
                        output[name][start:start+len(part)] = probability
                    del u, v
                for name in names:
                    predictions[f'{name}_{kind}_f{f}'] = output[name]
            progress[str(f)] = dict(features=909, interaction_features=interactions.metadata['output_columns'],
                fit_rows=len(tr), device='cuda:0', baseline_certificate=baseline_certificate,
                models=metadata, interaction_metadata=interactions.metadata,
                seconds=time.monotonic()-began)
            persist()
            print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
            del recipe, design, interactions, models, output
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        for name in names:
            oof = np.full(len(y), np.nan, dtype='float32')
            for f, (_, va) in enumerate(folds):
                oof[va] = predictions[f'{name}_foldval_f{f}']
            assert np.isfinite(oof).all()
            predictions[name+'_oof'] = oof
            predictions[name+'_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
            records.append(dict(run_id=name, status='complete',
                hypothesis='E39 full cumulative C2 elastic control or jointly fitted smooth interaction bundle',
                config=json.dumps(dict(summary['smooth_config'], member=name)), split_seed=42,
                oof_auc=float(roc_auc_score(y, oof)),
                fold_auc=json.dumps([float(roc_auc_score(y[va], oof[va])) for _, va in folds]),
                prediction_keys=name+'_oof,'+name+'_test', execution='Kaggle GPU'))
        persist()
        return
    if ROUND == 31:
        assert os.environ.get('FRAUD_SMOKE') == '1'
        probe_started = time.monotonic()
        summary.update(planned_experiments=['E39 cumulative smooth interaction resource probe'],
            validation='Resource and numerical probe only; no held-out AUC selection or completed CV',
            folds=0, reference_folds=5,
            smooth_config=dict(pairs=[list(p) for p in SmoothInteractionBank.pairs],
                auth_risk=True, quantile_knots=4, degree=3, l2_multipliers=[1., 10.],
                old_C=.02, old_l1_ratio=.5, new_l2='multiplier * 25 / actual fit rows',
                semantic_features=909, probe_rows=170000, max_probe_seconds=1800,
                full_time_gate_seconds=19800, full_memory_fraction=.8))
        rng = np.random.default_rng(51)
        toy_a = rng.normal(size=(1200, 3))
        toy_b = np.column_stack([toy_a[:, 0] * toy_a[:, 1], np.sin(toy_a[:, 2])])
        toy_y = (rng.random(1200) < expit(toy_a @ np.array([2., -1.5, 1.]) +
            toy_b @ np.array([1., -.5]) - .3)).astype('int8')
        equivalence = []
        for multiplier in (1., 10.):
            cpu_w, cpu_b, _ = fit_smooth_block_logistic(
                toy_a, toy_b, toy_y, np.zeros(3), 0., multiplier, backend='numpy')
            gpu_w, gpu_b, meta = fit_smooth_block_logistic(
                toy_a, toy_b, toy_y, np.zeros(3), 0., multiplier, backend='cupy')
            logits = np.column_stack([toy_a, toy_b]) @ (cpu_w - gpu_w) + cpu_b - gpu_b
            error = float(np.max(np.abs(logits)))
            assert error < 1e-4, ('E39 CPU/CUDA objective mismatch', error)
            equivalence.append(dict(multiplier=multiplier, max_logit_error=error,
                cuda_certificate=meta['max_kkt_residual']))
        summary['smooth_backend_equivalence'] = equivalence
        cp.get_default_memory_pool().free_all_blocks()
        ids, _ = train_test_split(folds[0][0], train_size=170000,
            stratify=y[folds[0][0]], random_state=20261111)
        predictions['smooth_probe_fit_index'] = ids.astype('int64')
        began = time.monotonic()
        recipe = Bank(ALL_PACKS, ENCODING_SEED)
        frame = recipe.fit_transform(XX.iloc[ids], y[ids])
        assert frame.shape[1] == 909
        design = Design()
        a = design.fit_transform(frame)
        del frame
        interactions = SmoothInteractionBank()
        b = interactions.fit_transform(XX.iloc[ids])
        feature_seconds = time.monotonic() - began
        assert a.shape[1] + b.shape[1] <= 1536
        began = time.monotonic()
        coefficient, bias, _ = fit_glm(a, y[ids], elastic=True)
        baseline_seconds = time.monotonic() - began
        certificate = dict(summary['solver_checks'][-1])
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
        fits = []
        for multiplier in (1., 10.):
            weights, intercept, meta = fit_smooth_block_logistic(
                a, b, y[ids], coefficient, bias, multiplier, backend='cupy')
            probability = expit(a[:128] @ weights[:a.shape[1]] +
                b[:128] @ weights[a.shape[1]:] + intercept)
            assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
            assert meta['max_kkt_residual'] < 1e-5
            fits.append(meta)
            print('SMOOTH_SOLVER_COMPLETE', json.dumps(meta), flush=True)
            del weights, probability
            cp.get_default_memory_pool().free_all_blocks()
        _, total = cp.cuda.runtime.memGetInfo()
        # Includes a 1.5x timing margin and twice the sampled feature-build
        # cost to allow validation/test transforms. This remains a projection,
        # not proof that iteration count scales linearly with training rows.
        projection = 300 + 1.5 * 5 * 559968 / len(ids) * (
            2 * feature_seconds + baseline_seconds + sum(m['seconds'] for m in fits))
        core_memory = 1.3 * 8 * 559968 * (a.shape[1] + b.shape[1] + 4)
        summary.update(status='smoke_complete',
            smooth_feature_metadata=interactions.metadata,
            resource_probe=dict(fit_rows=len(ids), semantic_features=909,
                base_columns=a.shape[1], extra_columns=b.shape[1],
                feature_seconds=feature_seconds, baseline_seconds=baseline_seconds,
                joint_fits=fits, baseline_certificate=certificate,
                cuda_verified=int(cp.cuda.Device().id) == 0, finite_inference_verified=True,
                gpu_total_bytes=int(total), full_core_memory_projection=core_memory,
                full_seconds_projection=projection,
                probe_seconds=time.monotonic() - probe_started,
                gate_passed=projection <= 19800 and core_memory <= .8 * total,
                limitation='No AUC computed. Time assumes approximate row scaling; CUDA memory is guarded again at every actual fit.'))
        persist()
        print('SMOOTH_RESOURCE_PROBE_COMPLETE', json.dumps(summary['resource_probe']), flush=True)
        raise SystemExit(0)
    if ROUND == 27:
        torch.set_num_threads(2)
        settings = dict(epochs=64, patience=8, batch_size=4096, lr=.0007,
            weight_decay=.01, residual_penalty=.001, frequencies=8, hidden=[256,128],
            dropout=[.1,.3], seed=20261111, feature_release='C2', semantic_features=909)
        summary.update(planned_experiments=['E30 frozen elastic plus periodic neural residual'], neural_residual_config=settings,
            validation='Five outer seed42 folds; inner stopping; fresh actual-fit C2 encoders/scalers/frozen elastic; fixed-duration full-outer neural refit')

        class ResidualNet(nn.Module):
            def __init__(self, width, raw_width, dropout):
                super().__init__()
                self.frequency=nn.Parameter(torch.randn(raw_width,8)*.1)
                self.body=nn.Sequential(nn.Linear(width+raw_width+raw_width*16,256),nn.ReLU(),nn.Dropout(dropout),
                    nn.Linear(256,128),nn.ReLU(),nn.Dropout(dropout))
                self.head=nn.Linear(128,1)
                nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
            def forward(self,a,raw):
                phase=2*np.pi*raw.clamp(-8,8)[:,:,None]*self.frequency[None,:,:]
                embedded=torch.cat([phase.sin(),phase.cos()],dim=2).flatten(1)
                return self.head(self.body(torch.cat([a,raw,embedded],dim=1))).squeeze(1)

        def fit_residual(a,raw,labels,margin,dropout,seed,stop=None,epochs=None):
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            net=ResidualNet(a.shape[1],raw.shape[1],dropout).cuda()
            optimizer=torch.optim.AdamW(net.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
            aa=torch.as_tensor(a,device='cuda');rr=torch.as_tensor(raw,device='cuda')
            yy=torch.as_tensor(labels.astype('float32'),device='cuda');zz=torch.as_tensor(margin.astype('float32'),device='cuda')
            with torch.no_grad():
                assert torch.count_nonzero(net(aa[:32],rr[:32])).item()==0
            best,best_epoch,stale=-np.inf,0,0
            began=time.monotonic()
            for ep in range(epochs or settings['epochs']):
                net.train();order=torch.randperm(len(labels),device='cuda')
                for start in range(0,len(labels),settings['batch_size']):
                    ids=order[start:start+settings['batch_size']];optimizer.zero_grad(set_to_none=True)
                    correction=net(aa[ids],rr[ids]);loss=nn.functional.binary_cross_entropy_with_logits(zz[ids]+correction,yy[ids])
                    loss=loss+settings['residual_penalty']*correction.square().mean()
                    assert torch.isfinite(loss)
                    loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
                if stop is not None:
                    b,br,by,bz=stop
                    value=float(roc_auc_score(by,predict_residual(net,b,br,bz)))
                    if value>best+1e-7:best,best_epoch,stale=value,ep+1,0
                    else:stale+=1
                    if stale>=settings['patience']:break
            torch.cuda.synchronize()
            assert next(net.parameters()).is_cuda
            del aa,rr,yy,zz,optimizer,order
            return net,int(epochs or best_epoch),dict(epochs_run=ep+1,selected_epoch=int(epochs or best_epoch),
                inner_auc=None if stop is None else best,seconds=time.monotonic()-began,device='cuda:0',zero_initialized_head=True)

        def predict_residual(net,a,raw,margin):
            net.eval();output=np.empty(len(a),dtype='float32')
            with torch.inference_mode():
                for start in range(0,len(a),8192):
                    end=min(start+8192,len(a))
                    correction=net(torch.as_tensor(a[start:end],device='cuda'),torch.as_tensor(raw[start:end],device='cuda'))
                    offset=torch.as_tensor(margin[start:end].astype('float32'),device='cuda')
                    output[start:end]=torch.sigmoid(offset+correction).cpu().numpy()
            assert np.isfinite(output).all() and np.all((output>=0)&(output<=1))
            return output

        def prepare(ids):
            recipe=Bank(ALL_PACKS,ENCODING_SEED);frame=recipe.fit_transform(XX.iloc[ids],y[ids])
            assert frame.shape[1]==909
            design=Design();a=design.fit_transform(frame);del frame
            coefficient,bias,_=fit_glm(a,y[ids],elastic=True)
            certificate=dict(summary['solver_checks'][-1]);raw_scaler=StandardScaler().fit(XX.iloc[ids][nums])
            raw=raw_scaler.transform(XX.iloc[ids][nums]).astype('float32')
            return recipe,design,raw_scaler,a,raw,(a@coefficient+bias).astype('float32'),coefficient,bias,certificate

        if os.environ.get('FRAUD_SMOKE')=='1':
            ids,_=train_test_split(folds[0][0],train_size=200000,stratify=y[folds[0][0]],random_state=20261111)
            ft,sv=train_test_split(ids,test_size=.15,stratify=y[ids],random_state=STOP_SEED)
            recipe,design,scaler,a,raw,z,coef,bias,cert=prepare(ft)
            b=design.transform(recipe.transform(XX.iloc[sv]));br=scaler.transform(XX.iloc[sv][nums]).astype('float32');bz=b@coef+bias
            gc.collect();cp.get_default_memory_pool().free_all_blocks();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            net,count,meta=fit_residual(a,raw,y[ft],z,.1,20261111,epochs=2)
            p=predict_residual(net,b[:128],br[:128],bz[:128]);peak=torch.cuda.max_memory_reserved();total=torch.cuda.get_device_properties(0).total_memory
            summary.update(status='smoke_complete',resource_probe=dict(fit_rows=len(ft),columns=a.shape[1],semantic_features=909,raw_numeric_features=len(nums),
                epochs=2,seconds=meta['seconds'],peak_reserved_bytes=peak,gpu_total_bytes=total,
                full_memory_projection=peak*559968/len(ft),full_epoch_seconds_projection=meta['seconds']/2*559968/len(ft),
                cuda_verified=True,zero_initialized_head=True,teacher_certificate=cert,refit_interface_passed=True))
            persist();print('NEURAL_RESIDUAL_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True)
            raise SystemExit(0)

        progress=summary.setdefault('c1_progress',{})
        for f,(tr,va) in enumerate(folds):
            if str(f) in progress:continue
            began=time.monotonic();chosen={};metadata={}
            ft,sv=train_test_split(tr,test_size=.15,stratify=y[tr],random_state=STOP_SEED+f+1)
            predictions[f'inner_index_f{f}']=sv.astype('int64')
            recipe,design,scaler,a,raw,z,coef,bias,probe_cert=prepare(ft)
            b=design.transform(recipe.transform(XX.iloc[sv]));br=scaler.transform(XX.iloc[sv][nums]).astype('float32');bz=b@coef+bias
            for dropout in settings['dropout']:
                key='d'+str(int(dropout*100)).zfill(2)
                net,count,meta=fit_residual(a,raw,y[ft],z,dropout,settings['seed']+f,stop=(b,br,y[sv],bz))
                chosen[key]=count;metadata[key]=dict(probe=meta);del net
                gc.collect();torch.cuda.empty_cache()
            del recipe,design,scaler,a,raw,z,coef,bias,b,br,bz
            gc.collect();cp.get_default_memory_pool().free_all_blocks();torch.cuda.empty_cache()
            recipe,design,scaler,a,raw,z,coef,bias,refit_cert=prepare(tr)
            for dropout in settings['dropout']:
                key='d'+str(int(dropout*100)).zfill(2);name=PREFIX+'neural_'+key
                net,count,meta=fit_residual(a,raw,y[tr],z,dropout,settings['seed']+f,epochs=chosen[key]);metadata[key]['refit']=meta
                for kind,frame in [('foldval',XX.iloc[va]),('foldtest',TT)]:
                    values=design.transform(recipe.transform(frame));r=scaler.transform(frame[nums]).astype('float32');offset=values@coef+bias
                    predictions[f'{name}_{kind}_f{f}']=predict_residual(net,values,r,offset)
                    del values,r,offset
                del net;gc.collect();torch.cuda.empty_cache()
            progress[str(f)]=dict(features=909,fit_rows=len(tr),inner_fit_rows=len(ft),rounds=chosen,models=metadata,
                teacher_certificates=dict(probe=probe_cert,refit=refit_cert),device='cuda:0',seconds=time.monotonic()-began)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            del recipe,design,scaler,a,raw,z,coef,bias
            gc.collect();cp.get_default_memory_pool().free_all_blocks();torch.cuda.empty_cache()
        for dropout in settings['dropout']:
            key='d'+str(int(dropout*100)).zfill(2);name=PREFIX+'neural_'+key;oof=np.full(len(y),np.nan,dtype='float32')
            for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
            predictions[name+'_oof']=oof;predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
            records.append(dict(run_id=name,status='complete',hypothesis='E30 periodic neural correction to frozen C2 elastic logit',
                config=json.dumps(dict(settings,dropout=dropout)),split_seed=42,oof_auc=float(roc_auc_score(y,oof)),
                fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds]),prediction_keys=name+'_oof,'+name+'_test',execution='Kaggle GPU'))
        persist();return
    if ROUND == 23:
        import urllib.request
        from sklearn.decomposition import PCA
        from huggingface_hub import hf_hub_download
        wheel_url = 'https://files.pythonhosted.org/packages/77/22/bbac2df399b8ed5a699bde38496ebb129a045c5d160fe52786727de932f3/tabicl-2.2.0-py3-none-any.whl'
        wheel = Path('/tmp/tabicl-2.2.0-py3-none-any.whl')
        urllib.request.urlretrieve(wheel_url, wheel)
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == 'c80b8ec2719be26bc0bf1dd758a2361f58019d8f7877038b785529a425789ce4'
        subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps',str(wheel)],check=True,timeout=180)
        from tabicl import TabICLClassifier
        checkpoint_revision = '4dcd344ece2c00be9e831fdd35bed57b5ad83e19'
        checkpoint_sha = 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
        checkpoint = hf_hub_download('jingang/TabICL',filename='tabicl-classifier-v2-20260212.ckpt',revision=checkpoint_revision)
        assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == checkpoint_sha
        versions.update(tabicl=importlib.metadata.version('tabicl'))
        params = dict(n_estimators=2,batch_size=1,kv_cache=True,model_path=checkpoint,allow_auto_download=False,
            device='cuda:0',use_amp=True,use_fa3=False,offload_mode='cpu',random_state=MODEL_SEED,n_jobs=2)
        summary.update(planned_experiments=['E28 TabICLv2 compressed full C2'],tabicl_config=dict(
            context_rows=20000,components=64,estimators=2,query_chunk=4096,checkpoint_revision=checkpoint_revision,
            checkpoint_sha256=checkpoint_sha,package='tabicl==2.2.0',
            features='All909 C2 semantic features via64-component projection, original24 columns,3 original-only teachers and actual-fit C2 teacher risk',
            note='Context is subsampled; full-run encoders/scaler/teacher fit only outer-training rows; projection uses context rows. No outer labels for fitting or stopping.'))
        progress = summary.setdefault('c1_progress',{})
        smoke_mode = os.environ.get('FRAUD_SMOKE') == '1'
        for f,(tr,va) in enumerate(folds):
            if str(f) in progress:
                continue
            started = time.monotonic()
            context,_ = train_test_split(tr,train_size=20000,stratify=y[tr],random_state=MODEL_SEED+f)
            fit_ids = context if smoke_mode else tr
            recipe = Bank(ALL_PACKS,ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[fit_ids],y[fit_ids]); assert frame.shape[1] == 909
            design = Design(); a = design.fit_transform(frame); del frame
            coefficient,bias,_ = fit_glm(a,y[fit_ids],elastic=True)
            if smoke_mode:
                context_positions = np.arange(len(context))
            else:
                context_positions = np.searchsorted(tr,context)
                assert np.array_equal(tr[context_positions],context)
            projector = PCA(n_components=64,svd_solver='randomized',random_state=MODEL_SEED)
            projector.fit(a[context_positions])
            raw_maps = {c:{v:i for i,v in enumerate(XX.iloc[fit_ids][c].dropna().unique())} for c in cats}
            risk_cols = ['source_rate_teacher_'+k for k in ['raw','spline','tree']]
            def representation(ids,encoded):
                projected = projector.transform(encoded).astype('float32')
                raw = np.column_stack([XX.iloc[ids][c].to_numpy(dtype='float32') for c in nums]+
                    [XX.iloc[ids][c].map(raw_maps[c]).fillna(-1).to_numpy(dtype='float32') for c in cats])
                risk = np.column_stack([XX.iloc[ids][c].to_numpy(dtype='float32') for c in risk_cols]+
                    [expit(encoded@coefficient+bias).astype('float32')])
                result = np.column_stack([projected,raw,risk]).astype('float32')
                assert result.shape[1] == 92 and np.isfinite(result).all()
                return result
            cx = representation(context,a[context_positions]); del a
            gc.collect(); cp.get_default_memory_pool().free_all_blocks(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = TabICLClassifier(**params)
            cache_started = time.monotonic(); model.fit(cx,y[context]); cache_seconds = time.monotonic()-cache_started
            assert str(model.device_).startswith('cuda') and next(model.model_.parameters()).is_cuda
            cache_memory = torch.cuda.max_memory_reserved()
            if smoke_mode:
                ids = va[:4096]
                q = design.transform(recipe.transform(XX.iloc[ids]))
                query = representation(ids,q); del q
                inference_started = time.monotonic(); prediction = model.predict_proba(query)[:,1]; inference_seconds=time.monotonic()-inference_started
                assert np.isfinite(prediction).all() and np.all((prediction>=0)&(prediction<=1))
                total_memory=torch.cuda.get_device_properties(0).total_memory
                peak=torch.cuda.max_memory_reserved()
                summary.update(status='smoke_complete',resource_probe=dict(context_rows=len(context),query_rows=len(ids),semantic_features=909,model_features=92,
                    cache_seconds=cache_seconds,query_seconds=inference_seconds,gpu_peak_reserved=peak,gpu_total_bytes=total_memory,
                    full_fivefold_inference_seconds_projection=inference_seconds*5*(len(va)+len(TT))/len(ids),
                    cuda_verified=True,device=str(model.device_),note='Resource/interface probe only. No sample AUC used for model selection.'))
                persist(); print('TABICL_RESOURCE_PROBE_COMPLETE',json.dumps(summary['resource_probe']),flush=True)
                raise SystemExit(0)
            predictions[f'tabicl_context_index_f{f}'] = context.astype('int64')
            for kind,total in [('foldval',len(va)),('foldtest',len(TT))]:
                dest = np.empty(total,dtype='float32')
                for start in range(0,total,4096):
                    if kind == 'foldval':
                        ids=va[start:start+4096]; encoded=design.transform(recipe.transform(XX.iloc[ids])); query=representation(ids,encoded)
                    else:
                        ids=np.arange(start,min(start+4096,len(TT))); encoded=design.transform(recipe.transform(TT.iloc[ids]))
                        projected=projector.transform(encoded).astype('float32')
                        raw=np.column_stack([TT.iloc[ids][c].to_numpy(dtype='float32') for c in nums]+[TT.iloc[ids][c].map(raw_maps[c]).fillna(-1).to_numpy(dtype='float32') for c in cats])
                        risk=np.column_stack([TT.iloc[ids][c].to_numpy(dtype='float32') for c in risk_cols]+[expit(encoded@coefficient+bias).astype('float32')])
                        query=np.column_stack([projected,raw,risk]).astype('float32')
                    dest[start:start+len(ids)]=model.predict_proba(query)[:,1]
                    del encoded,query
                assert np.isfinite(dest).all() and np.all((dest>=0)&(dest<=1))
                predictions[f'{PREFIX}tabicl_{kind}_f{f}']=dest
            progress[str(f)]=dict(features=909,model_features=92,context_rows=len(context),fit_rows=len(fit_ids),cache_seconds=cache_seconds,
                gpu_cache_memory=cache_memory,device=str(model.device_),teacher_certificate=dict(summary['solver_checks'][-1]),
                outer_auc=float(roc_auc_score(y[va],predictions[f'{PREFIX}tabicl_foldval_f{f}'])),seconds=time.monotonic()-started)
            persist();print('C1_FOLD_COMPLETE',f,json.dumps(progress[str(f)]),flush=True)
            del model,cx,recipe,design,projector,coefficient,bias
            gc.collect();cp.get_default_memory_pool().free_all_blocks();torch.cuda.empty_cache()
        name=PREFIX+'tabicl';oof=np.full(len(y),np.nan,dtype='float32')
        for f,(_,va) in enumerate(folds):oof[va]=predictions[f'{name}_foldval_f{f}']
        predictions[name+'_oof']=oof;predictions[name+'_test']=np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)],axis=0).astype('float32')
        records.append(dict(run_id=name,status='complete',hypothesis='E28 TabICLv2 on full-bank projection and fold-local risk',config=json.dumps(summary['tabicl_config']),
            split_seed=42,oof_auc=float(roc_auc_score(y,oof)),fold_auc=json.dumps([progress[str(f)]['outer_auc'] for f in range(5)]),
            prediction_keys=name+'_oof,'+name+'_test',execution='Kaggle GPU'))
        persist();return
    if ROUND in (20, 61):
        refit_policy = ROUND == 61
        cost_probe = refit_policy and os.environ.get('FRAUD_SMOKE') == '1'
        params = dict(objective='reg:logistic', eval_metric='auc', tree_method='hist',
            device='cuda:0', max_depth=3, min_child_weight=80, reg_lambda=30,
            eta=.035, max_delta_step=1, subsample=.85, colsample_bytree=1.,
            max_bin=128, nthread=2, seed=MODEL_SEED)
        summary.update(planned_experiments=['E24 hard-label control', 'E24 soft-target distillation'],
            validation='Outer stratified five-fold; inner stopping; fresh actual-fit transforms and teacher; full-outer refits',
            distillation_config=dict(params=params, max_rounds=1500, inner_patience=120,
                hard_label_weight=.5, teacher_weight=.5, training_rows='Actual fitting partition only; no test/validation rows',
                teacher=dict(C=.02, l1_ratio=.5),
                note='Conventional training-set distillation. Teacher and student share fitting rows; the entire outer fold remains excluded.'))
        tiny_x = np.random.default_rng(MODEL_SEED).normal(size=(2000, 12)).astype('float32')
        tiny_soft = (.1 + .8 * expit(tiny_x[:, 0])).astype('float32')
        tiny_dm = xgb.QuantileDMatrix(tiny_x, label=tiny_soft, max_bin=128, nthread=2)
        tiny_model = xgb.train(params, tiny_dm, num_boost_round=2)
        device = json.loads(tiny_model.save_config())['learner']['generic_param']['device']
        assert device.startswith('cuda'), 'No XGB student CPU fallback'
        assert np.isfinite(tiny_model.predict(tiny_dm)).all()
        summary['distillation_api_probe'] = dict(fractional_labels_supported=True, device=device, rows=2000,
            note='API/CUDA check only; no sampled AUC used for selection')
        del tiny_x, tiny_soft, tiny_dm, tiny_model
        gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        names = dict(teacher=PREFIX + 'teacher_elastic', control=PREFIX + 'residual_control', distilled=PREFIX + 'distilled')
        progress = summary.setdefault('c1_progress', {})
        began = time.monotonic()
        jobs = [(f, -1, tr, va) for f,(tr,va) in enumerate(folds)]
        if refit_policy:
            jobs = []
            for f,(tr,va) in enumerate(folds):
                if cost_probe and f:
                    break
                jobs.append((f,-1,tr,va))
                for bag,(fit,_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED).split(tr,y[tr])):
                    jobs.append((f,bag,tr[fit],va))
                    if cost_probe:
                        break
            summary.update(planned_experiments=['E68 full-fold refit versus five-fold averaging'],
                           refit_policy=dict(cost_probe=cost_probe, inner_bags=5,
                                             validation='Same held-out outer rows for both policies'))
        for f, bag, tr, va in jobs:
            job = f'{f}_{bag}' if refit_policy else str(f)
            if job in progress:
                print('RESUMED_C1_FOLD', f, flush=True)
                continue
            fold_start = time.monotonic()
            ft, sv = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=STOP_SEED + f + 1 + 5*(bag+1))
            predictions[f'inner_index_f{job}'] = sv.astype('int64')
            chosen, inner_auc, certificates = {}, {}, {}
            for stage in ['probe', 'refit']:
                fit_ids, eval_ids = (ft, sv) if stage == 'probe' else (tr, va)
                recipe = Bank(ALL_PACKS, ENCODING_SEED)
                frame = recipe.fit_transform(XX.iloc[fit_ids], y[fit_ids])
                assert frame.shape[1] == 909
                design = Design()
                a = design.fit_transform(frame)
                del frame
                b = design.transform(recipe.transform(XX.iloc[eval_ids]))
                coefficient, bias, _ = fit_glm(a, y[fit_ids], elastic=True)
                certificates[stage] = dict(summary['solver_checks'][-1])
                z_fit = (a @ coefficient + bias).astype('float32')
                z_eval = (b @ coefficient + bias).astype('float32')
                hard = y[fit_ids].astype('float32')
                soft = (.5 * hard + .5 * expit(z_fit)).astype('float32')
                assert np.isfinite(soft).all() and np.all((soft >= 0) & (soft <= 1))
                dtrain = xgb.QuantileDMatrix(a, label=hard, base_margin=z_fit, max_bin=128, nthread=2)
                deval = xgb.QuantileDMatrix(b, label=y[eval_ids] if stage=='probe' or not refit_policy else None, base_margin=z_eval, ref=dtrain, max_bin=128, nthread=2)
                del a, b
                gc.collect(); cp.get_default_memory_pool().free_all_blocks()
                if stage == 'refit' and not refit_policy:
                    test_frame = recipe.transform(TT)
                    t = design.transform(test_frame)
                    z_test = (t @ coefficient + bias).astype('float32')
                    dtest = xgb.QuantileDMatrix(t, base_margin=z_test, ref=dtrain, max_bin=128, nthread=2)
                    predictions[f'{names["teacher"]}_foldval_f{f}'] = expit(z_eval).astype('float32')
                    predictions[f'{names["teacher"]}_foldtest_f{f}'] = expit(z_test).astype('float32')
                    del test_frame, t
                    gc.collect()
                students = [('distilled',soft)] if refit_policy else [('control',hard),('distilled',soft)]
                for kind, target in students:
                    dtrain.set_label(target)
                    kwargs = dict(evals=[(deval, 'inner')], early_stopping_rounds=120) if stage == 'probe' else {}
                    booster = xgb.train(params, dtrain, num_boost_round=1500 if stage == 'probe' else chosen[kind],
                        verbose_eval=False, **kwargs)
                    actual_device = json.loads(booster.save_config())['learner']['generic_param']['device']
                    assert actual_device.startswith('cuda'), 'No XGB student CPU fallback'
                    if stage == 'probe':
                        chosen[kind] = int(booster.best_iteration) + 1
                        value = booster.predict(deval, iteration_range=(0, chosen[kind]))
                        inner_auc[kind] = float(roc_auc_score(y[eval_ids], value))
                    else:
                        assert booster.num_boosted_rounds() == chosen[kind]
                        queries = [('foldval', deval)] if refit_policy else [('foldval', deval), ('foldtest', dtest)]
                        for label, dm in queries:
                            value = booster.predict(dm).astype('float32')
                            assert np.isfinite(value).all() and np.all((value >= 0) & (value <= 1))
                            predictions[f'{names[kind]}_{label}_f{job}'] = value
                    del booster
                    gc.collect()
                if stage == 'refit' and not refit_policy:
                    del dtest, z_test
                del dtrain, deval, coefficient, bias
                del z_fit, z_eval, hard, soft, recipe, design
                gc.collect(); cp.get_default_memory_pool().free_all_blocks(); torch.cuda.empty_cache()
            if refit_policy:
                progress[job] = dict(fit_rows=len(tr), validation_rows=len(va), features=909,
                                     rounds=chosen['distilled'], teacher_certificates=certificates,
                                     seconds=time.monotonic()-fold_start)
                persist()
                print('E68_FIT_COMPLETE', job, json.dumps(progress[job]), flush=True)
                continue
            progress[str(f)] = dict(features=909, rounds=chosen, inner_auc=inner_auc,
                teacher_certificates=certificates,
                outer_auc={kind: float(roc_auc_score(y[va], predictions[f'{name}_foldval_f{f}'])) for kind, name in names.items()},
                seconds=time.monotonic() - fold_start)
            persist()
            print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
        if refit_policy:
            if cost_probe:
                projected = began-START
                projected += 1.3*5*(progress['0_-1']['seconds']+5*progress['0_0']['seconds'])
                summary['resource_probe'] = dict(projected_seconds=projected)
                summary['status'] = 'smoke_complete'
                persist()
                print('E68_RESOURCE_PROBE_COMPLETE', json.dumps(summary['resource_probe']), flush=True)
                raise SystemExit(0)
            for policy in ('refit','bagged'):
                oof = np.full(len(y),np.nan,dtype='float32')
                for f,(_,va) in enumerate(folds):
                    k = list(range(5)) if policy=='bagged' else [-1]
                    oof[va] = np.mean([predictions[f'{PREFIX}distilled_foldval_f{f}_{b}'] for b in k],axis=0)
                assert np.isfinite(oof).all()
                predictions[f'{PREFIX}{policy}_oof'] = oof
                records.append(dict(run_id=f'{PREFIX}{policy}',status='complete',
                                    oof_auc=float(roc_auc_score(y,oof)),
                                    fold_auc=json.dumps([float(roc_auc_score(y[va],oof[va])) for _,va in folds])))
            persist()
            return
        for kind, name in names.items():
            oof = np.full(len(y), np.nan, dtype='float32')
            for f, (_, va) in enumerate(folds):
                oof[va] = predictions[f'{name}_foldval_f{f}']
            assert np.isfinite(oof).all()
            predictions[name + '_oof'] = oof
            predictions[name + '_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
            records.append(dict(run_id=name, status='complete', hypothesis='E24 ' + kind + '; complete C2 bank and fold-local teacher',
                config=json.dumps(summary['distillation_config']), split_seed=SPLIT_SEED, encoding_seed=ENCODING_SEED,
                model_seed=MODEL_SEED, cv='stratified-5fold-inner-stopping-full-outer-refit',
                oof_auc=float(roc_auc_score(y, oof)), fold_auc=json.dumps([progress[str(f)]['outer_auc'][kind] for f in range(5)]),
                prediction_keys=name + '_oof,' + name + '_test', versions=json.dumps(versions), fingerprints=json.dumps(fingerprints),
                seconds=time.monotonic() - began, execution='Kaggle GPU'))
        persist()
        return
    if ROUND == 14:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                        'pytabkit==1.8.0'], check=True, timeout=180)
        from pytabkit import RealMLP_TD_Classifier
        versions.update({p: importlib.metadata.version(p) for p in
                         ['pytabkit', 'pytorch-lightning', 'torchmetrics']})
        settings = dict(device='cuda:0', random_state=MODEL_SEED, n_cv=1, n_refit=0,
            n_ens=4, ens_av_before_softmax=False, n_threads=2, verbosity=0,
            n_epochs=64, batch_size=4096, predict_batch_size=4096,
            hidden_sizes=[256, 256, 256], lr=.04, use_ls=False,
            num_emb_type='none', tfms=['smooth_clip'], val_metric_name='1-auc_ovr',
            use_best_mean_epoch_for_cv=True, use_early_stopping=True,
            early_stopping_additive_patience=8, early_stopping_multiplicative_patience=1.)
        name = PREFIX + 'realmlp'
        summary.update(planned_experiments=['E15'], realmlp_config=settings,
            validation='Outer stratified five-fold; inner stopping; fresh full-outer C1 transforms and fixed-epoch refit',
            predeclared_blend=dict(elastic=.65, realmlp=.10, public_gpt2=.25),
            predeclared_replacement=dict(realmlp=.75, public_gpt2=.25),
            preprocessing_note='C1 Design fits on actual training rows; library smooth_clip is stateless')

        def fit_network(a, labels, b=None, stop_labels=None, epochs=None, profile=False):
            kwargs = dict(settings)
            if profile:
                kwargs.update(n_epochs=2, use_early_stopping=False)
            if epochs is not None:
                kwargs.update(stop_epoch=int(epochs), use_early_stopping=False)
            model = RealMLP_TD_Classifier(**kwargs)
            if b is not None:
                model.fit(a, labels, X_val=b, y_val=stop_labels)
            else:
                model.fit(a, labels, val_idxs=np.empty(0, dtype='int64'))
            # Lightning may move parameters to CPU during trainer teardown. The
            # interface records where fitting actually ran; restore CUDA for
            # inference rather than mistaking teardown for a CPU fallback.
            assert model.alg_interface_.device == 'cuda:0', 'No neural CPU fallback'
            assert torch.cuda.max_memory_allocated() > 0, 'No CUDA allocation observed'
            model.to('cuda:0')
            assert all(p.is_cuda for p in model.alg_interface_.model.parameters())
            assert model.get_params()['n_ens'] == 4
            if epochs is not None:
                return model, int(epochs)
            selected = model.fit_params_.get('stop_epoch', {})
            if isinstance(selected, dict):
                selected = selected['1-auc_ovr']
            selected = int(round(float(selected)))
            assert 1 <= selected <= kwargs['n_epochs'], model.fit_params_
            return model, selected

        if os.environ.get('FRAUD_SMOKE') == '1':
            ids, _ = train_test_split(np.arange(len(y)), train_size=200000, stratify=y, random_state=MODEL_SEED)
            ft, sv = train_test_split(ids, test_size=.15, stratify=y[ids], random_state=STOP_SEED)
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[ft], y[ft])
            design = Design()
            a = design.fit_transform(frame)
            b = design.transform(recipe.transform(XX.iloc[sv]))
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            model, count = fit_network(a, y[ft], b, y[sv], profile=True)
            duration = time.monotonic() - started
            p = model.predict_proba(b[:128])[:, 1]
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            memory = int(torch.cuda.max_memory_reserved())
            total = int(torch.cuda.get_device_properties(0).total_memory)
            summary['resource_probe'] = dict(rows=len(ft), columns=a.shape[1], epochs=2,
                members=4, fit_seconds=duration, peak_torch_reserved_bytes=memory,
                gpu_total_bytes=total, selected_epoch_interface=count,
                full_row_linear_memory_projection=memory * (559968 / len(ft)),
                full_epoch_seconds_linear_projection=duration / 2 * (559968 / len(ft)),
                note='Resource/API check only; no sampled AUC used for model selection')
            del model
            gc.collect(); torch.cuda.empty_cache()
            # Exercise the explicit no-validation refit path as well.
            refit, _ = fit_network(a[:4096], y[ft[:4096]], epochs=1, profile=True)
            assert np.isfinite(refit.predict_proba(b[:32])).all()
            summary['resource_probe']['no_validation_refit_interface_passed'] = True
            summary['status'] = 'smoke_complete'
            persist()
            print('REALMLP_SMOKE_COMPLETE', json.dumps(summary), flush=True)
            raise SystemExit(0)

        progress = summary.setdefault('c1_progress', {})
        began = time.monotonic()
        for f, (tr, va) in enumerate(folds):
            if str(f) in progress:
                print('RESUMED_C1_FOLD', f, flush=True)
                continue
            fold_start = time.monotonic()
            ft, sv = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=STOP_SEED + f + 1)
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[ft], y[ft])
            design = Design()
            a = design.fit_transform(frame)
            b = design.transform(recipe.transform(XX.iloc[sv]))
            probe, count = fit_network(a, y[ft], b, y[sv])
            inner_auc = float(roc_auc_score(y[sv], probe.predict_proba(b)[:, 1]))
            predictions[f'inner_index_f{f}'] = sv.astype('int64')
            del probe, recipe, design, frame, a, b
            gc.collect(); torch.cuda.empty_cache()
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            frame = recipe.fit_transform(XX.iloc[tr], y[tr])
            design = Design()
            a = design.fit_transform(frame)
            model, _ = fit_network(a, y[tr], epochs=count)
            del a
            for label, raw in [('foldval', XX.iloc[va]), ('foldtest', TT)]:
                transformed = recipe.transform(raw)
                data = design.transform(transformed)
                positive = model.predict_proba(data)[:, 1].astype('float32')
                assert np.isfinite(positive).all() and np.all((positive >= 0) & (positive <= 1))
                predictions[f'{name}_{label}_f{f}'] = positive
                del transformed, data
            progress[str(f)] = dict(auc=float(roc_auc_score(y[va], predictions[f'{name}_foldval_f{f}'])),
                epochs=count, inner_auc=inner_auc, features=frame.shape[1],
                seconds=time.monotonic() - fold_start)
            persist()
            print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
            del model, recipe, design, frame
            gc.collect(); torch.cuda.empty_cache()
        oof = np.full(len(y), np.nan, dtype='float32')
        for f, (_, va) in enumerate(folds):
            oof[va] = predictions[f'{name}_foldval_f{f}']
        assert np.isfinite(oof).all()
        predictions[name + '_oof'] = oof
        predictions[name + '_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
        records.append(dict(run_id=name, status='complete', hypothesis='E15 four-member RealMLP on the complete C1 bank',
            config=json.dumps(settings), split_seed=SPLIT_SEED, encoding_seed=ENCODING_SEED, model_seed=MODEL_SEED,
            cv='stratified-5fold-inner-stopping-refit', oof_auc=float(roc_auc_score(y, oof)),
            fold_auc=json.dumps([progress[str(f)]['auc'] for f in range(5)]),
            selected_epochs=json.dumps([progress[str(f)]['epochs'] for f in range(5)]),
            feature_counts=json.dumps([progress[str(f)]['features'] for f in range(5)]),
            seconds=time.monotonic() - began, versions=json.dumps(versions), fingerprints=json.dumps(fingerprints),
            execution='Kaggle GPU', prediction_keys=name + '_oof,' + name + '_test'))
        persist()
        return
    if ROUND == 17:
        # Final refit of the evaluated C2 recipe. Test outputs only: there is
        # deliberately no full-refit OOF array or claimed new validation AUC.
        summary.update(planned_experiments=['E21 full-data final refit'],
            validation='Test-only final refit; recipe CV reference is in rounds 15/16',
            prediction_kind='full_data_refit_test_only',
            folds=0, reference_folds=5,
            c1_configs=dict(C=.02, l1_ratio=.5, tol=1e-6, max_iter=2000))
        recipe = Bank(ALL_PACKS, ENCODING_SEED)
        fit = recipe.fit_transform(XX, y)
        assert fit.shape[1] == 909
        design = Design()
        a = design.fit_transform(fit)
        coef, bias, iterations = fit_glm(a, y, elastic=True)
        del a, fit
        gc.collect()
        transformed = recipe.transform(TT)
        a = design.transform(transformed)
        probability = expit(a @ coef + bias).astype('float32')
        assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
        name = PREFIX + 'elastic_full_refit'
        predictions[name + '_test'] = probability
        summary.update(status='complete', full_fit_rows=len(y), feature_count=909,
            design_columns=len(coef), training_seconds=time.monotonic() - START)
        records.append(dict(run_id=name, status='complete',
            hypothesis='Full-data final refit of the evaluated complete C2 recipe; no new OOF claim',
            config=json.dumps(summary['c1_configs']), fit_rows=len(y), split_seed=SPLIT_SEED,
            encoding_seed=ENCODING_SEED, model_seed=MODEL_SEED, cv='Reference recipe CV in rounds 15/16; test-only full fit',
            prediction_keys=name + '_test', versions=json.dumps(versions), fingerprints=json.dumps(fingerprints),
            execution='Kaggle GPU', max_kkt_residual=summary['solver_checks'][-1]['max_kkt_residual']))
        persist()
        signal.alarm(0)
        print('FULL_REFIT_COMPLETE', json.dumps(summary), flush=True)
        raise SystemExit(0)
    if ROUND in (12, 13, 15, 16):
        # The selected GLM has fixed hyperparameters and no early-stopping
        # duration. Reproduce its outer refits directly; no inner probe is needed.
        name = PREFIX + ({12: 'elastic_verified', 13: 'elastic_confirmation',
                          15: 'elastic_source_teachers', 16: 'elastic_source_confirmation'}[ROUND])
        summary.update(planned_experiments=['E12 numerical verification' if ROUND == 12 else 'E17'],
            validation='Stratified five-fold; fixed C1 elastic-net; no early-stopping parameters',
            c1_configs=dict(C=.02, l1_ratio=.5, tol=1e-6, max_iter=2000),
            omitted_probe_reason='Fixed GLM uses convergence, not validation-selected iterations')
        if ROUND in (15, 16):
            summary.update(planned_experiments=['E19' if ROUND == 15 else 'E19 historical confirmation'],
                validation='Stratified five-fold; fixed C2 elastic-net; independent-original-only teachers; no stopping selection')
        progress = summary.setdefault('c1_progress', {})
        began = time.monotonic()
        for f, (tr, va) in enumerate(folds):
            if str(f) in progress:
                print('RESUMED_C1_FOLD', f, flush=True)
                continue
            fold_start = time.monotonic()
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            fit = recipe.fit_transform(XX.iloc[tr], y[tr])
            if ROUND in (15, 16):
                assert fit.shape[1] == 909, 'C2 must retain C1 plus all 16 new channels'
            design = Design()
            a = design.fit_transform(fit)
            coef, bias, iterations = fit_glm(a, y[tr], elastic=True)
            del a
            scores = []
            for label, frame in [('foldval', XX.iloc[va]), ('foldtest', TT)]:
                transformed = recipe.transform(frame)
                a = design.transform(transformed)
                pred = expit(a @ coef + bias).astype('float32')
                assert np.isfinite(pred).all() and np.all((pred >= 0) & (pred <= 1))
                predictions[f'{name}_{label}_f{f}'] = pred
                del transformed, a
            progress[str(f)] = dict(auc=float(roc_auc_score(y[va], predictions[f'{name}_foldval_f{f}'])),
                iterations=iterations, features=fit.shape[1], design_columns=len(coef),
                max_kkt_residual=summary['solver_checks'][-1]['max_kkt_residual'],
                seconds=time.monotonic() - fold_start)
            persist()
            print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
            del recipe, design, fit, coef
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        oof = np.full(len(y), np.nan, dtype='float32')
        for f, (_, va) in enumerate(folds):
            oof[va] = predictions[f'{name}_foldval_f{f}']
        assert np.isfinite(oof).all()
        predictions[name + '_oof'] = oof
        predictions[name + '_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
        records.append(dict(run_id=name, status='complete',
            hypothesis='Cumulative C2 identity basis and independent-original-only teachers; verified elastic-net' if ROUND in (15, 16) else 'Frozen C1 elastic-net with per-fit KKT validation; matched split verification' if ROUND == 12 else 'Frozen C1 elastic-net confirmation on historical folds',
            config=json.dumps(summary['c1_configs']), split_seed=SPLIT_SEED, model_seed=MODEL_SEED,
            encoding_seed=ENCODING_SEED, cv='stratified-5fold-fixed-hyperparameters',
            oof_auc=float(roc_auc_score(y, oof)), fold_auc=json.dumps([progress[str(f)]['auc'] for f in range(5)]),
            feature_counts=json.dumps([progress[str(f)]['features'] for f in range(5)]),
            seconds=time.monotonic() - began, fingerprints=json.dumps(fingerprints), versions=json.dumps(versions),
            execution='Kaggle GPU', prediction_keys=name + '_oof,' + name + '_test'))
        persist()
        return
    if os.environ.get('FRAUD_SMOKE') == '1':
        ids, _ = train_test_split(np.arange(len(y)), train_size=4096, stratify=y, random_state=MODEL_SEED)
        bank = Bank(ALL_PACKS, ENCODING_SEED)
        frame = bank.fit_transform(XX.iloc[ids], y[ids])
        other = bank.transform(TT.iloc[:128])
        design = Design()
        a = design.fit_transform(frame)
        b = design.transform(other)
        assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape[1] == b.shape[1]
        fit_glm(a, y[ids]); fit_glm(a, y[ids], elastic=True)
        summary.update(status='smoke_complete', semantic_features=frame.shape[1], design_columns=a.shape[1])
        persist()
        print('C1_SMOKE_COMPLETE', json.dumps(summary), flush=True)
        raise SystemExit(0)

    names = ['r11_e11_glm_boost', 'r11_e12_elastic', 'r11_e13_xgb_margin']
    summary['c1_configs'] = dict(l2=dict(C=.1), elastic=dict(C=.02, l1_ratio=.5),
                                lgb=dict(leaves=4, lr=.04, min_leaf=150, l2=20, max_rounds=3500, patience=150),
                                xgb=dict(depth=2, child_weight=80, l2=30, lr=.045, subsample=.85, max_rounds=2200, patience=120))
    progress = summary.setdefault('c1_progress', {})
    # Probe/refit share matrices and the L2 margins across E11 and E13.
    for f, (tr, va) in enumerate(folds):
        if str(f) in progress:
            print('RESUMED_C1_FOLD', f, flush=True)
            continue
        inner_tr, inner_va = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=STOP_SEED + f + 1)
        chosen, inner_auc = {}, {}
        fold_started = time.monotonic()
        for stage, fit_ids, eval_ids in [('probe', inner_tr, inner_va), ('refit', tr, va)]:
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            fit = recipe.fit_transform(XX.iloc[fit_ids], y[fit_ids])
            evaluation = recipe.transform(XX.iloc[eval_ids])
            design = Design()
            a = design.fit_transform(fit)
            b = design.transform(evaluation)
            host_free = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            assert a.nbytes * 2 < host_free, 'Host memory guard for model training copies'
            print('C1_RESOURCE', f, stage, fit.shape, a.shape, 'matrix_gb', a.nbytes / 1e9,
                  'host_free_gb', host_free / 1e9, flush=True)
            if stage == 'probe' and f == 0:
                timing = time.monotonic()
                fit_glm(a[:50000], y[fit_ids[:50000]])
                seconds = time.monotonic() - timing
                summary['resource_probe'] = dict(rows=50000, columns=a.shape[1], solver_seconds=seconds,
                                                 note='Resource/convergence check only; no AUC model selection')
                assert seconds < 120, 'Revise full-batch budget after unexpectedly slow solver probe'
            c, intercept, iterations = fit_glm(a, y[fit_ids])
            margins_fit = (a @ c + intercept).astype('float32')
            margins_eval = (b @ c + intercept).astype('float32')
            predictions[f'c1_glm_iterations_{stage}_f{f}'] = np.array([iterations], dtype='int64')
            ec, ei, _ = fit_glm(a, y[fit_ids], elastic=True)
            elastic_eval = expit(b @ ec + ei).astype('float32')
            test_frame = recipe.transform(TT) if stage == 'refit' else None
            glm_test = elastic_test = None
            if test_frame is not None:
                test_design = design.transform(test_frame)
                glm_test = (test_design @ c + intercept).astype('float32')
                elastic_test = expit(test_design @ ec + ei).astype('float32')
                del test_design
            del a, b, design, c, ec, recipe
            gc.collect()
            fit, evaluation, *extra = encode_native(fit, evaluation, *([test_frame] if test_frame is not None else []))
            if extra:
                test_frame = extra[0]
            # LightGBM special-character handling follows the historical f0.. schema.
            for frame in [fit, evaluation] + ([test_frame] if test_frame is not None else []):
                frame.columns = [f'f{j}' for j in range(frame.shape[1])]
            dataset = lgb.Dataset(fit, label=y[fit_ids], init_score=margins_fit)
            valid = [] if stage == 'refit' else [lgb.Dataset(evaluation, label=y[eval_ids], init_score=margins_eval, reference=dataset)]
            lgb_model = lgb.train(dict(objective='binary', metric='auc', num_leaves=4, learning_rate=.04,
                min_data_in_leaf=150, lambda_l2=20, feature_fraction=1., verbosity=-1, num_threads=4,
                seed=MODEL_SEED, deterministic=True, force_col_wise=True), dataset,
                num_boost_round=chosen.get('lgb', 3500), valid_sets=valid,
                callbacks=[lgb.early_stopping(150, verbose=False)] if stage == 'probe' else [])
            lgb_eval = expit(lgb_model.predict(evaluation, raw_score=True) + margins_eval).astype('float32')
            lgb_test = expit(lgb_model.predict(test_frame, raw_score=True) + glm_test).astype('float32') if stage == 'refit' else None
            if stage == 'probe':
                chosen['lgb'] = int(lgb_model.best_iteration)
            del lgb_model, dataset, valid
            gc.collect()
            xgb_model = XGBClassifier(max_depth=2, min_child_weight=80, reg_lambda=30, learning_rate=.045,
                subsample=.85, colsample_bytree=1., tree_method='hist', device='cuda', enable_categorical=True,
                eval_metric='auc', random_state=MODEL_SEED, n_jobs=2, n_estimators=chosen.get('xgb', 2200),
                **({'early_stopping_rounds': 120} if stage == 'probe' else {}))
            xgb_model.fit(fit, y[fit_ids], base_margin=margins_fit, verbose=False,
                **({'eval_set': [(evaluation, y[eval_ids])], 'base_margin_eval_set': [margins_eval]} if stage == 'probe' else {}))
            assert json.loads(xgb_model.get_booster().save_config())['learner']['generic_param']['device'].startswith('cuda')
            xgb_eval = xgb_model.predict_proba(evaluation, base_margin=margins_eval)[:, 1]
            xgb_test = xgb_model.predict_proba(test_frame, base_margin=glm_test)[:, 1] if stage == 'refit' else None
            if stage == 'probe':
                chosen['xgb'] = int(xgb_model.best_iteration) + 1
                inner_auc = {n: float(roc_auc_score(y[eval_ids], p)) for n, p in zip(names, [lgb_eval, elastic_eval, xgb_eval])}
            else:
                for name, vp, tp in zip(names, [lgb_eval, elastic_eval, xgb_eval], [lgb_test, elastic_test, xgb_test]):
                    assert np.isfinite(vp).all() and np.isfinite(tp).all()
                    predictions[f'{name}_foldval_f{f}'] = np.asarray(vp, dtype='float32')
                    predictions[f'{name}_foldtest_f{f}'] = np.asarray(tp, dtype='float32')
            count = fit.shape[1]
            del fit, evaluation, test_frame, extra, xgb_model
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
        progress[str(f)] = dict(rounds=chosen, inner_auc=inner_auc, features=count, seconds=time.monotonic() - fold_started)
        persist()
        print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
    for name in names:
        oof = np.full(len(y), np.nan, dtype='float32')
        for f, (_, va) in enumerate(folds):
            oof[va] = predictions[f'{name}_foldval_f{f}']
        predictions[name + '_oof'] = oof
        predictions[name + '_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
        records.append(dict(run_id=name, status='complete', hypothesis='C1 shared cumulative bank; ' + name,
            config=json.dumps(summary['c1_configs']), split_seed=SPLIT_SEED, encoding_seed=ENCODING_SEED,
            model_seed=MODEL_SEED, cv='stratified-5fold-inner-stopping-refit', oof_auc=float(roc_auc_score(y, oof)),
            fold_auc=json.dumps([float(roc_auc_score(y[va], oof[va])) for _, va in folds]),
            fingerprints=json.dumps(fingerprints), versions=json.dumps(versions), execution='Kaggle GPU',
            feature_counts=json.dumps([progress[str(f)]['features'] for f in range(5)])))
    persist()


persist()
if ROUND in (11, 12, 13, 14, 15, 16, 17, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63):
    try:
        run_c1_batch()
    except Exception as error:
        summary.update(status='partial', error=repr(error))
        persist()
        raise
    configs = [{'name': r['run_id']} for r in records if r['status'] == 'complete']
for config in ([] if ROUND in (11, 12, 13, 14, 15, 16, 17, 20, 23, 27, 31, 33, 35, 38, 40, 44, 48, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63) else configs):
    try:
        run(config)
    except TimeoutError:
        summary['budget_exhausted'] = True
        break

if ROUND == 54:
    assert len(records)==1 and len(summary['c1_progress'])==5
    summary.update(status='complete',training_seconds=time.monotonic()-START,candidates=[])
    persist();(OUT/'candidates.json').write_text('[]');signal.alarm(0)
    print('DIGIT_CV_COMPLETE',flush=True);raise SystemExit(0)

if ROUND == 61:
    assert len(records)==2 and len(summary['c1_progress'])==30
    summary.update(status='complete', training_seconds=time.monotonic()-START, candidates=[])
    persist()
    signal.alarm(0)
    print('E68_REFIT_POLICY_COMPLETE', flush=True)
    raise SystemExit(0)

if ROUND in (52, 53, 55, 56, 57, 58, 60, 62, 63):
    assert len(records)==(3 if ROUND==63 else 2) and len(summary['c1_progress'])==5
    summary.update(status='complete',training_seconds=time.monotonic()-START,candidates=[],selection_rule='Fixed E56 exploratory additions' if ROUND==52 else 'Fixed 10% blend subject to independent audit and second split')
    persist();(OUT/'candidates.json').write_text('[]');signal.alarm(0)
    print('INTERACTION_TARGET_CV_COMPLETE',flush=True);raise SystemExit(0)

if ROUND==48:
    assert len(records)==4 and len(summary['c1_progress'])==5
    summary.update(status='complete',training_seconds=time.monotonic()-START,candidates=[],selection_rule='E54 four fixed paired inference outputs; independent audit and incremental review required')
    persist();(OUT/'candidates.json').write_text('[]');signal.alarm(0)
    print('COUNT_MATCHED_CV_COMPLETE',flush=True);raise SystemExit(0)

completed = [r for r in records if r['status'] == 'complete']
assert completed, 'No complete five-fold models'
summary['pairwise_prediction_correlations'] = {
    a['run_id'] + '|' + b['run_id']: float(np.corrcoef(predictions[a['run_id'] + '_oof'], predictions[b['run_id'] + '_oof'])[0, 1])
    for a, b in combinations(completed, 2)}
# Fixed equal weights, specified before examining labels; no learned meta-model score inflation.
if len(completed) == len(configs) and len(completed) > 1:
    name = PREFIX + 'fixed_blend'
    for suffix in ['_oof', '_test']:
        predictions[name + suffix] = np.mean([predictions[r['run_id'] + suffix] for r in completed], axis=0).astype('float32')
    scores = [float(roc_auc_score(y[va], predictions[name + '_oof'][va])) for _, va in folds]
    records.append(dict(run_id=name, status='complete', hypothesis='Predeclared equal blend of all complete cumulative-feature model recipes',
                        oof_auc=float(roc_auc_score(y, predictions[name + '_oof'])), fold_auc=json.dumps(scores),
                        cv='stratified-5fold-fixed-weights', prediction_keys=name + '_oof,' + name + '_test'))
best = max([r for r in records if r['status'] == 'complete'], key=lambda r: r['oof_auc'])
summary['selected_individual'] = best['run_id']
summary['selection_rule'] = 'Select model/blend by OOF for candidate preparation; score is selection evidence, not an untouched final estimate. Retain all features.'

def submission(label, run_id):
    probability = predictions[run_id + '_test']
    assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
    output = sample.copy()
    output['is_fraud'] = probability
    filename = 'submission_' + label + '.csv'
    output.to_csv(OUT / filename, index=False, float_format='%.10f')
    loaded = pd.read_csv(OUT / filename)
    assert loaded.columns.tolist() == sample.columns.tolist() and np.array_equal(loaded.id, sample.id)
    assert loaded.id.is_unique and loaded.is_fraud.between(0, 1).all()
    score = next(r['oof_auc'] for r in records if r['run_id'] == run_id)
    return {'model': run_id, 'filename': filename, 'oof_auc': score}

candidates = [submission('best', best['run_id'])]
summary['failed_models'] = [r for r in records if r['status'] != 'complete']
summary['candidates'] = candidates
summary['training_seconds'] = time.monotonic() - START
summary['status'] = 'complete' if len(completed) == len(configs) else 'partial'
persist()
(OUT / 'candidates.json').write_text(json.dumps(candidates, indent=2))
signal.alarm(0)
print('ROUND_COMPLETE', json.dumps(summary), flush=True)
