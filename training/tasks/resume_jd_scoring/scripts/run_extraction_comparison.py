#!/usr/bin/env python3
"""Paired model-only comparison; never starts production services."""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/root/resume')
TASK = ROOT / 'training/tasks/resume_jd_scoring'
EXTRACT = ROOT / 'training/tasks/resume_json_extraction'
DATA = ROOT / 'data/matching_benchmark'
OUT = TASK / 'reports/matching_benchmark_v1/06_extraction_comparison_20260918'
CONFIG = EXTRACT / 'configs/task_v3_3000_final.yaml'
ADAPTER = EXTRACT / 'outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2'
DEVICE = 1

def save(path, value):
    if path.exists():
        raise RuntimeError(f'Refusing overwrite: {path}')
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def idle():
    gpus = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'], text=True)
    uuid = dict(tuple(p.strip() for p in line.split(',',1)) for line in gpus.splitlines())[str(DEVICE)]
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'], text=True)
    if any(line.split(',')[0].strip() == uuid for line in apps.splitlines()):
        raise RuntimeError(f'GPU {DEVICE} occupied; no process was stopped')

def run(args, log):
    idle()
    print('START', log.name, datetime.now(timezone.utc).isoformat(), flush=True)
    with log.open('x') as f:
        subprocess.run([sys.executable, '-u', *map(str,args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    print('DONE', log.name, flush=True)

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader((DATA/'manifests/resume_manifest.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 69 and len({r['resume_id'] for r in rows}) == 69
    sys.path.insert(0, str(EXTRACT/'scripts'))
    from metrics_v2 import schema_valid_v2, evaluate_resume_v2
    train_targets, train_images = set(), set()
    train_count = 0
    for name in ['synthetic_resume_v2_1000','synthetic_resume_v3_3000']:
        base = ROOT/'data'/name
        for line in (base/'data/splits/train.jsonl').open():
            x = json.loads(line)
            train_targets.add(canonical(x['target']))
            train_images.add(digest(base/x['image']))
            train_count += 1
    targets, manifest, overlaps = [], [], []
    for r in rows:
        image = DATA/r['image_path_or_pattern']
        target = json.loads((DATA/r['gt_json_file']).read_text())
        target = target.get('target',target)
        assert schema_valid_v2(target), r['resume_id']
        ih, th = digest(image), canonical(target)
        if ih in train_images or th in train_targets:
            overlaps.append(r['resume_id'])
        targets.append({'sample_id':r['resume_id'],'target':target})
        manifest.append({'resume_id':r['resume_id'],'image_sha256':ih,'target_sha256':th})
    save(OUT/'audit.json', {'benchmark_count':69,'training_rows_checked':train_count,'exact_file_or_target_overlap':overlaps,'limitations':'Exact overlap checks do not establish independent template families or real-world generalization.','config_sha256':digest(CONFIG),'adapter_sha256':digest(ADAPTER/'adapter_model.safetensors'),'samples':manifest})
    if overlaps:
        raise RuntimeError(f'Train overlap detected: {overlaps}')
    with (OUT/'targets.jsonl').open('x') as f:
        for x in targets:
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
    print('CPU_AUDIT_OK samples=69 train_rows=3200', flush=True)
    gold = {x['sample_id']:x['target'] for x in targets}
    for condition in ['zero_shot','v3']:
        folder = OUT/condition
        folder.mkdir()
        args = [TASK/'scripts/run_deepseek_json_benchmark.py','--benchmark-root',DATA,'--config',CONFIG,'--output-jsonl',folder/'predictions.jsonl','--output-summary',folder/'summary.json','--device',DEVICE]
        if condition == 'v3':
            args += ['--adapter-dir',ADAPTER]
        run(args, folder/'inference.log')
        preds = [json.loads(line) for line in (folder/'predictions.jsonl').open()]
        assert len(preds) == 69
        for x in preds:
            x['sample_id'] = x['resume_id']
        # A separate format adapter preserves original model outputs unchanged.
        semantic_folder = folder/'semantic_input'
        semantic_folder.mkdir()
        with (semantic_folder/'predictions.jsonl').open('x') as f:
            for x in preds:
                f.write(json.dumps(x,ensure_ascii=False)+'\n')
        totals = {s:{'matched':0,'gold':0,'predicted':0} for s in ['work','education','projects','skills']}
        for x in preds:
            t = gold[x['resume_id']]
            p = x['parsed_output'] if x['schema_valid'] else {'basics':{k:'' for k in ['name','label','email','phone']},'work':[],'education':[],'projects':[],'skills':[]}
            result = evaluate_resume_v2(p,t)
            for s in totals:
                totals[s]['matched'] += result[s]['matched_items']
                totals[s]['gold'] += len(t[s])
                totals[s]['predicted'] += len(p[s])
        for s, v in totals.items():
            v['precision'] = v['matched']/v['predicted'] if v['predicted'] else 0.0
            v['recall'] = v['matched']/v['gold'] if v['gold'] else 0.0
            v['f1'] = 2*v['matched']/(v['predicted']+v['gold']) if v['predicted']+v['gold'] else 1.0
        save(folder/'all_sample_item_detection.json', {'policy':'All 69 gold resumes counted; schema-invalid output treated as unusable empty extraction.','sections':totals})
        run([EXTRACT/'scripts/evaluate_semantic_metrics.py','--run-dir',semantic_folder,'--target-jsonl',OUT/'targets.jsonl','--output',folder/'semantic_metrics_bertscore.json','--metric','bertscore','--model-type',ROOT/'models/roberta-large','--device',f'cuda:{DEVICE}','--batch-size','4'], folder/'semantic.log')
    columns = ['model','JSON parse rate','Schema rate','Strict complete success','Semantic coverage','work.summary BERTScore','projects.description BERTScore','work item F1 (all samples)','education item F1 (all samples)','projects item F1 (all samples)','skills item F1 (all samples)','Mean seconds','Peak GPU MiB']
    report = '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
    for c in ['zero_shot','v3']:
        folder = OUT/c
        s = json.loads((folder/'summary.json').read_text())
        b = json.loads((folder/'semantic_metrics_bertscore.json').read_text())
        d = json.loads((folder/'all_sample_item_detection.json').read_text())['sections']
        values = [c,s['json_parse_rate'],s['schema_valid_rate'],s['complete_success_rate'],b['semantic_coverage_rate'],b['semantic_means'].get('work.summary'),b['semantic_means'].get('projects.description'),*[d[k]['f1'] for k in d],s['latency_seconds_mean'],s['peak_gpu_memory_mb']]
        report += '| '+' | '.join(f'{x:.4f}' if isinstance(x,float) else str(x) if x is not None else 'N/A' for x in values)+' |\n'
    report += '\nSame 69 images, prompt and decoding; no repair, normalization, retry or Qwen. BERTScore is conditional on schema-valid aligned pairs, not accuracy; missing and invalid extractions are accounted for separately. See per-field semantic reports and all-sample item detection reports.\n'
    (OUT/'comparison.md').write_text(report,encoding='utf-8')
    print('EXTRACTION_COMPARISON_OK',str(OUT),flush=True)

if __name__ == '__main__':
    main()
