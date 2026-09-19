#!/usr/bin/env python3
"""Frozen test300 paired extraction comparison, no production services."""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/root/resume')
EXTRACT = ROOT/'training/tasks/resume_json_extraction'
TASK = ROOT/'training/tasks/resume_jd_scoring'
DATA = ROOT/'data/synthetic_resume_v3_3000'
CONFIG = EXTRACT/'configs/task_v3_3000_final.yaml'
OLD = EXTRACT/'runs/v3_final/v3_final_epoch2_test300_final_v1'
OUT = TASK/'reports/extraction_test300_20260918'
ADAPTER = EXTRACT/'outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2'
GPU = 1
ZERO_NAME = 'exp1_zero_shot_test300_20260918'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def fingerprint(target):
    return hashlib.sha256(json.dumps(target,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def read(path):
    return [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]

def save(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n')

def idle():
    gs=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuid=dict(tuple(x.strip() for x in l.split(',',1)) for l in gs.splitlines())[str(GPU)]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True)
    if any(l.split(',')[0].strip()==uuid for l in apps.splitlines()):
        raise RuntimeError('Selected GPU occupied; no existing process was stopped')

def run(args,log):
    idle()
    print('START',log.name,datetime.now(timezone.utc).isoformat(),flush=True)
    with log.open('x') as f:
        subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',log.name,flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(EXTRACT/'scripts'))
    from evaluate_baseline import load_config
    from metrics_v2 import parse_prediction_v2,schema_valid_v2,evaluate_resume_v2,summarize_records_v2
    config=load_config(CONFIG)
    tests=read(DATA/'data/splits/test.jsonl')
    train=read(EXTRACT/'prepared_data/v3_3000_v2_replay_train.jsonl')
    # V2 initialization saw all 800 V2 training samples, not just replay 500.
    v2=ROOT/'data/synthetic_resume_v2_1000'
    initial_train=read(v2/'data/splits/train.jsonl')
    hashes={fingerprint(x['target']) for x in train+initial_train}
    image_hashes=set()
    for x in train:
        p=Path(x['image'])
        if not p.is_absolute():
            p=DATA/p
        image_hashes.add(sha(p))
    for x in initial_train:
        image_hashes.add(sha(v2/x['image']))
    overlaps=[]
    assert len(tests)==300 and len({x['sample_id'] for x in tests})==300
    samples=[]
    for x in tests:
        assert schema_valid_v2(x['target']),x['sample_id']
        ih=sha(DATA/x['image'])
        if ih in image_hashes or fingerprint(x['target']) in hashes:
            overlaps.append(x['sample_id'])
        samples.append({'sample_id':x['sample_id'],'image_sha256':ih,'target_sha256':fingerprint(x['target'])})
    manifest=json.loads((OLD/'run_manifest.json').read_text())
    saved=read(OLD/'predictions.jsonl')
    assert [x['sample_id'] for x in saved]==[x['sample_id'] for x in tests]
    assert manifest['status']=='completed' and manifest['split']=='test'
    assert manifest['prompt']==config['prompt'].strip()
    assert manifest['generation']==config['baseline']['generation']
    assert manifest['inference']==config['baseline']['inference']
    assert manifest['adapter_dir']==str(ADAPTER)
    assert manifest['adapter_sha256']['adapter_model.safetensors']==sha(ADAPTER/'adapter_model.safetensors')
    assert not any(str(x.get('error') or '').startswith('INFERENCE_') for x in saved)
    assert all(x.get('generation_stop_reason') and x.get('effective_max_new_tokens')<=3072 and not x.get('json_completion_guard') for x in saved)
    save(OUT/'audit.json',{'test_count':300,'continued_training_rows':len(train),'initial_training_rows':len(initial_train),'exact_image_file_or_target_overlap':overlaps,'fixed_test_sha256':sha(DATA/'data/splits/test.jsonl'),'reused_v3_raw_predictions':str(OLD/'predictions.jsonl'),'reused_v3_raw_sha256':sha(OLD/'predictions.jsonl'),'prompt':manifest['prompt'],'inference':manifest['inference'],'generation':manifest['generation'],'adapter_sha256':manifest['adapter_sha256'],'samples':samples,'limitations':['Exact duplicate checking does not prove template-family independence.','Original run has no per-image hash; reuse checks sample IDs, paths, current targets, parameters and adapter hash.','Synthetic test does not establish real-world generalization.'],'evaluation_policy':'Only raw outputs are evaluated; safe normalization/suffix results from existing evaluator are ignored.'})
    if overlaps:
        raise RuntimeError(f'Test/train exact overlap: {overlaps}')
    print('TEST300_CPU_AUDIT_OK overlap=0 V3_RAW_REUSE_VERIFIED',flush=True)
    run([EXTRACT/'scripts/evaluate_baseline.py','--config',CONFIG,'--split','test','--limit','300','--device',GPU,'--run-name',ZERO_NAME],OUT/'zero_shot_inference.log')
    zero_dir=EXTRACT/'runs/v3_final'/ZERO_NAME
    zero_manifest=json.loads((zero_dir/'run_manifest.json').read_text())
    for key in ['prompt','inference','generation','base_model']:
        assert zero_manifest[key]==manifest[key],key
    assert zero_manifest['adapter_dir'] is None
    gold={x['sample_id']:x['target'] for x in tests}
    for condition,source in [('zero_shot',zero_dir),('v3',OLD)]:
        folder=OUT/condition
        folder.mkdir()
        preds=read(source/'predictions.jsonl')
        assert [x['sample_id'] for x in preds]==[x['sample_id'] for x in tests]
        totals={s:{'matched':0,'predicted':0,'gold':0} for s in ['work','education','projects','skills']}
        raw_records=[]
        for x in preds:
            t=gold[x['sample_id']]
            p=parse_prediction_v2(x['raw_output'])
            record={k:v for k,v in x.items() if not k.startswith('safe_') and not k.startswith('json_suffix_')}
            record.update(parsed_output=p.value,json_parse_ok=p.json_parse_ok,schema_valid=p.schema_valid,error=p.error,counts=evaluate_resume_v2(p.value,t) if p.schema_valid else None)
            raw_records.append(record)
            for s in totals:
                totals[s]['gold']+=len(t[s])
                if p.schema_valid:
                    totals[s]['matched']+=record['counts'][s]['matched_items']
                    totals[s]['predicted']+=len(p.value[s])
        with (folder/'predictions.jsonl').open('x') as f:
            for r in raw_records:
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
        summary=summarize_records_v2(raw_records,include_safe_normalization=False)
        save(folder/'summary.json',summary)
        for s,v in totals.items():
            v['precision']=v['matched']/v['predicted'] if v['predicted'] else 0.0
            v['recall']=v['matched']/v['gold'] if v['gold'] else 0.0
            v['f1']=2*v['matched']/(v['predicted']+v['gold']) if v['predicted']+v['gold'] else 1.0
        save(folder/'all_sample_item_detection.json',{'policy':'All 300 GT samples in denominator; invalid schema is unusable empty extraction.','sections':totals})
        run([EXTRACT/'scripts/evaluate_semantic_metrics.py','--run-dir',folder,'--target-jsonl',DATA/'data/splits/test.jsonl','--output',folder/'semantic_metrics_bertscore.json','--metric','bertscore','--model-type',ROOT/'models/roberta-large','--device',f'cuda:{GPU}','--batch-size','4'],folder/'semantic.log')
    headers=['模型','JSON可解析率','Schema合格率','严格完全成功率','语义覆盖率','工作总结BERTScore','项目描述BERTScore','工作条目F1（全样本）','教育条目F1（全样本）','项目条目F1（全样本）','技能条目F1（全样本）','平均耗时/秒']
    table='| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'
    for condition in ['zero_shot','v3']:
        folder=OUT/condition
        s=json.loads((folder/'summary.json').read_text())
        b=json.loads((folder/'semantic_metrics_bertscore.json').read_text())
        d=json.loads((folder/'all_sample_item_detection.json').read_text())['sections']
        values=[condition,s['json_parse_rate'],s['schema_valid_rate'],s['complete_success_rate'],b['semantic_coverage_rate'],b['semantic_means'].get('work.summary'),b['semantic_means'].get('projects.description'),*[d[k]['f1'] for k in d],s['latency_seconds_mean']]
        table+='| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) if v is not None else 'N/A' for v in values)+' |\n'
    table+='\n同一固定300份test、短Prompt、3072上限；不使用Qwen或修复结果。BERTScore是Schema合格且条目对齐后的条件语义分数，不等于准确率；须同时阅读覆盖率、全样本条目指标和各字段计数。V3复用冻结后的原始测试输出，零微调新运行。\n'
    (OUT/'comparison.md').write_text(table,encoding='utf-8')
    print('TEST300_EXTRACTION_COMPARISON_OK',OUT,flush=True)

if __name__=='__main__':
    main()
