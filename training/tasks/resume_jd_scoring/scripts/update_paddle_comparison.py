#!/usr/bin/env python3
"""Add segmented PaddleOCR results to the canonical comparison artifacts."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path('/root/resume/training/tasks/resume_jd_scoring/reports/matching_benchmark_v1')
BASE=ROOT/'05_complete_chain'
NEW=ROOT/'07_paddle_segmented'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def metric(path):
    value=json.loads(path.read_text())
    macro=value['macro']
    return {**macro['ndcg'],'spearman':macro['spearman'],'pairwise_accuracy':macro['pairwise_accuracy']}

def write(path,text):
    temp=path.with_name('.'+path.name+'.tmp')
    temp.write_text(text,encoding='utf-8')
    os.replace(temp,path)

report=json.loads((BASE/'comparison.json').read_text())
report['report_version']='v6_segmented_paddle'
specs=[
 ('paddleocr_segmented_bm25','BM25','paddle_segmented_bm25_ranking.json'),
 ('paddleocr_segmented_bge_en','BGE-base-en-v1.5','paddle_segmented_bge_en_ranking.json'),
]
report['results']=[row for row in report['results'] if row['id'] not in {x[0] for x in specs}]
for ident,ranker,name in specs:
    path=NEW/name
    report['results'].append({'id':ident,'input_source':'PaddleOCR reconstructed-page raw text','ocr':'PaddleOCR 2.6.2, 1685px reconstructed pages, 96px overlap and boundary de-duplication','ranker':ranker,'sample_count':150,'metrics':metric(path),'source_file':str(path)})
summary=json.loads((NEW/'paddle_segmented_ocr_summary.json').read_text())
report['paddle_segmented_ocr']={
 'resume_count':summary['sample_count'],'failure_count':summary['failure_count'],
 'known_page_count_samples':summary['known_page_count_samples'],'fixed_height_samples':summary['fixed_height_samples'],
 'page_height':summary['page_height'],'overlap':summary['overlap'],
 'detected_lines':summary['total_detected_lines'],'deduplicated_lines':summary['total_deduplicated_lines'],
 'aggregate_character_volume_ratio_vs_gt':summary['aggregate_character_volume_ratio'],
 'note':'Character-volume ratio is diagnostic only, not OCR accuracy or a ranking metric.',
 'raw_text_sha256':sha(NEW/'paddle_segmented_raw_text.jsonl')}
report.setdefault('scope_notes',[]).append('Segmented PaddleOCR differs from the original PaddleOCR row only in long-image page reconstruction, overlap and boundary-line de-duplication; downstream BM25/BGE settings are unchanged.')
write(BASE/'comparison.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')

headers=['实验','NDCG@3','NDCG@5','NDCG@10','Spearman','Pairwise Accuracy','有效分数']
lines=['# 英文简历岗位匹配基线汇总：加入公平 PaddleOCR 分页基线','', '10 个 JD、69 份简历、150 条固定配对。候选集合固定，不评价 Stage1 召回。','', '| '+' | '.join(headers)+' |','|---|---:|---:|---:|---:|---:|---:|']
for row in report['results']:
    m=row['metrics']
    lines.append(f"| {row['id']} | {m['ndcg@3']:.4f} | {m['ndcg@5']:.4f} | {m['ndcg@10']:.4f} | {m['spearman']:.4f} | {m['pairwise_accuracy']:.4f} | {row['sample_count']} |")
old=next(x for x in report['results'] if x['id']=='paddleocr_bm25')['metrics']
new=next(x for x in report['results'] if x['id']=='paddleocr_segmented_bm25')['metrics']
oldb=next(x for x in report['results'] if x['id']=='paddleocr_bge_en')['metrics']
newb=next(x for x in report['results'] if x['id']=='paddleocr_segmented_bge_en')['metrics']
lines += ['', '## PaddleOCR 长图修正结果','', '| 路线 | 原始长图 | 分页/切片 | 变化 |','|---|---:|---:|---:|',f"| BM25 Spearman | {old['spearman']:.4f} | {new['spearman']:.4f} | {new['spearman']-old['spearman']:+.4f} |",f"| BGE Spearman | {oldb['spearman']:.4f} | {newb['spearman']:.4f} | {newb['spearman']-oldb['spearman']:+.4f} |",f"| BM25 NDCG@5 | {old['ndcg@5']:.4f} | {new['ndcg@5']:.4f} | {new['ndcg@5']-old['ndcg@5']:+.4f} |",f"| BGE NDCG@5 | {oldb['ndcg@5']:.4f} | {newb['ndcg@5']:.4f} | {newb['ndcg@5']-oldb['ndcg@5']:+.4f} |",'',f"PaddleOCR 分页后 69/69 成功，OCR 字符量为 GT 的 {summary['aggregate_character_volume_ratio']:.2%}；该比例仅用于诊断文本量，不代表字符准确率。",'', 'V3 完整容错链路：V3 首次输出 → 末尾修复/安全规范化 → 短 Prompt 重试 → 模型识别原文 → Qwen。','', 'Grade 阈值仍未校准，因此正式表只报告排名指标。']
write(BASE/'comparison.md','\n'.join(lines)+'\n')
# Keep a self-contained copy with the new experiment outputs.
write(NEW/'comparison.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')
write(NEW/'comparison.md','\n'.join(lines)+'\n')
print('PADDLE_SEGMENTED_COMPARISON_UPDATED')
