#!/usr/bin/env python3
"""PaddleOCR baseline with reconstructed-page slicing and overlap de-duplication."""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_ROOT = Path('/root/resume/data/matching_benchmark')
SPACE_RE = re.compile(r'\s+')
PUNCT_RE = re.compile(r'[^a-z0-9]+')


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def page_counts(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(row['benchmark_id']): int(row['page_count'])
        for row in value.get('records', [])
        if row.get('benchmark_id') and row.get('page_count')
    }


def normalized(text: str) -> str:
    return PUNCT_RE.sub('', SPACE_RE.sub(' ', text).strip().lower())


def extract_lines(result: Any, y_offset: int, chunk_index: int) -> list[dict[str, Any]]:
    if not result or not result[0]:
        return []
    lines = []
    for item in result[0]:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box, recognition = item[0], item[1]
        if not isinstance(recognition, (list, tuple)) or not recognition:
            continue
        text = str(recognition[0]).strip()
        if not text:
            continue
        confidence = float(recognition[1]) if len(recognition) > 1 else None
        try:
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            x = sum(xs) / len(xs)
            y = y_offset + sum(ys) / len(ys)
        except (TypeError, ValueError, IndexError, ZeroDivisionError):
            x, y = 0.0, float(y_offset)
        lines.append({
            'text': text,
            'normalized': normalized(text),
            'confidence': confidence,
            'x': round(x, 3),
            'global_y': round(y, 3),
            'chunk_index': chunk_index,
        })
    return lines


def duplicate(candidate: dict[str, Any], accepted: list[dict[str, Any]], overlap: int) -> bool:
    norm = candidate['normalized']
    if not norm:
        return False
    for prior in reversed(accepted):
        distance = abs(float(candidate['global_y']) - float(prior['global_y']))
        if distance > overlap * 2.5:
            if prior['global_y'] < candidate['global_y']:
                break
            continue
        if abs(int(candidate['chunk_index']) - int(prior['chunk_index'])) != 1:
            continue
        other = prior['normalized']
        if norm == other or SequenceMatcher(None, norm, other).ratio() >= 0.92:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--lang', default='en')
    parser.add_argument('--page-height', type=int, default=1685)
    parser.add_argument('--overlap', type=int, default=96)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise RuntimeError('output already exists')
    if args.page_height <= 2 * args.overlap or args.overlap < 0:
        raise ValueError('invalid page height or overlap')

    from paddleocr import PaddleOCR
    root = args.benchmark_root.resolve()
    manifest = rows(root/'manifests/resume_manifest.csv')
    if args.limit:
        manifest = manifest[:args.limit]
    known_counts = page_counts(root/'resumes/selection_manifest.json')
    engine = PaddleOCR(use_angle_cls=True, lang=args.lang, use_gpu=False, show_log=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()
    failures = []
    diagnostics = []
    with args.output.open('x', encoding='utf-8') as stream:
        for index, row in enumerate(manifest, 1):
            started = time.perf_counter()
            resume_id = row['resume_id']
            image_path = root/row['image_path_or_pattern']
            try:
                with Image.open(image_path) as source:
                    image = source.convert('RGB')
                inferred_count = max(1, round(image.height / args.page_height))
                count = known_counts.get(resume_id, inferred_count)
                if image.height != count * args.page_height:
                    count = inferred_count
                    boundary_source = 'fixed_height_fallback'
                else:
                    boundary_source = 'selection_manifest' if resume_id in known_counts else 'fixed_height_inferred'
                chunks = []
                all_lines = []
                for chunk_index in range(count):
                    nominal_top = chunk_index * args.page_height
                    nominal_bottom = min(image.height, (chunk_index + 1) * args.page_height)
                    top = max(0, nominal_top - (args.overlap if chunk_index else 0))
                    bottom = min(image.height, nominal_bottom + (args.overlap if chunk_index + 1 < count else 0))
                    crop = np.asarray(image.crop((0, top, image.width, bottom)))
                    result = engine.ocr(crop, cls=True)
                    found = extract_lines(result, top, chunk_index)
                    all_lines.extend(found)
                    chunks.append({'index':chunk_index,'top':top,'bottom':bottom,'detected_lines':len(found)})
                all_lines.sort(key=lambda value:(value['global_y'],value['x'],value['chunk_index']))
                accepted=[]
                duplicates=0
                for line in all_lines:
                    if duplicate(line,accepted,args.overlap):
                        duplicates += 1
                    else:
                        accepted.append(line)
                text='\n'.join(line['text'] for line in accepted).strip()
                payload={'resume_id':resume_id,'raw_text':text,'ocr_method':'paddleocr_segmented','image_path':str(image_path),'page_count':count,'boundary_source':boundary_source,'page_height':args.page_height,'overlap':args.overlap,'chunk_count':len(chunks),'detected_line_count':len(all_lines),'deduplicated_line_count':duplicates,'kept_line_count':len(accepted),'chunks':chunks,'latency_seconds':round(time.perf_counter()-started,4)}
            except Exception as exc:
                failures.append({'resume_id':resume_id,'error':repr(exc)})
                payload={'resume_id':resume_id,'raw_text':'','ocr_method':'paddleocr_segmented','image_path':str(image_path),'error':repr(exc),'latency_seconds':round(time.perf_counter()-started,4)}
            stream.write(json.dumps(payload,ensure_ascii=False)+'\n')
            stream.flush()
            diagnostics.append(payload)
            print(f"sample={index}/{len(manifest)} id={resume_id} pages={payload.get('page_count',0)} chars={len(payload['raw_text'])} lines={payload.get('kept_line_count',0)} dedup={payload.get('deduplicated_line_count',0)} error={payload.get('error','none')}",flush=True)

    # OCR completeness is diagnostic only and is not used by the ranking evaluator.
    gt_chars=ocr_chars=0
    ratios=[]
    for row in manifest:
        gt=(root/row['raw_text_file']).read_text(encoding='utf-8')
        out=next(item['raw_text'] for item in diagnostics if item['resume_id']==row['resume_id'])
        g=len(SPACE_RE.sub('',gt)); o=len(SPACE_RE.sub('',out))
        gt_chars += g; ocr_chars += o
        ratios.append(o/g if g else 0.0)
    report={'method':'paddleocr_segmented','sample_count':len(manifest),'failure_count':len(failures),'failures':failures,'page_height':args.page_height,'overlap':args.overlap,'known_page_count_samples':sum(r['resume_id'] in known_counts for r in manifest),'fixed_height_samples':sum(r['resume_id'] not in known_counts for r in manifest),'total_detected_lines':sum(x.get('detected_line_count',0) for x in diagnostics),'total_deduplicated_lines':sum(x.get('deduplicated_line_count',0) for x in diagnostics),'gt_nonspace_chars':gt_chars,'ocr_nonspace_chars':ocr_chars,'aggregate_character_volume_ratio':ocr_chars/gt_chars if gt_chars else None,'mean_per_resume_character_volume_ratio':sum(ratios)/len(ratios) if ratios else None,'elapsed_seconds':round(time.perf_counter()-started_all,3),'output':str(args.output.resolve())}
    args.summary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('PADDLE_SEGMENTED_OCR_OK' if not failures else 'PADDLE_SEGMENTED_OCR_PARTIAL')
    return 0 if not failures else 2


if __name__=='__main__':
    raise SystemExit(main())
