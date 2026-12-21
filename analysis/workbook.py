"""Create a per-run workbook from saved answers, scores, traces and gold packets."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, median

from openpyxl import Workbook
from common.config import ROOT, load_config
from common.records import read_jsonl
from evaluation.score import load_packets, required_evidence


def stage_split(record, trace, prices):
    if record.system == 'holyfield':
        steps = trace['steps']
        last = steps[-1]
        answer_cost, answer_time = last['cost_usd'], last['latency_s']
    else:
        response = trace['raw_response']
        usage = response['usage']
        price = prices[record.model]
        answer_cost = (usage['inputTokens'] * price['input'] + usage['outputTokens'] * price['output']
                       + usage.get('cacheReadInputTokens', 0) * price.get('cache_read', price['input'])
                       + usage.get('cacheWriteInputTokens', 0) * price.get('cache_write', price['input'])) / 1_000_000
        answer_time = response['metrics']['latencyMs'] / 1000
    retrieval_cost = record.cost_usd - answer_cost
    retrieval_time = record.latency_s - answer_time
    assert retrieval_cost >= -1e-8 and retrieval_time >= -1e-6
    assert math.isclose(retrieval_cost + answer_cost, record.cost_usd, abs_tol=1e-8)
    assert math.isclose(retrieval_time + answer_time, record.latency_s, abs_tol=1e-6)
    return retrieval_cost, retrieval_time, answer_cost, answer_time


def build(dataset, run, out, scores=None):
    os.environ['HOLYFIELD_DATASET'] = dataset
    cfg = load_config()
    base = ROOT / cfg['paths']['results']
    records = list(read_jsonl(base / 'raw' / (run + '.jsonl')))
    if not records:
        raise ValueError('Empty run')
    first = records[0]
    score_path = Path(scores) if scores else base / (run.split('_')[0] + '_' + first.rung + '_scores.csv')
    with score_path.open() as f:
        scores = {r['question_id']: r for r in csv.DictReader(f)}
    facts_path = score_path.with_name(score_path.stem + '_facts.csv')
    verdicts = {}
    if facts_path.exists():
        with facts_path.open() as f:
            verdicts = {(r['question_id'], r['fact_id']): r for r in csv.DictReader(f)}
    packets = load_packets(ROOT / cfg['paths']['entlore'] / 'golden_packets.jsonl')
    ledger = [json.loads(x) for x in (ROOT / cfg['paths']['ops_ledger']).read_text().splitlines() if x.strip()]
    corpus = [x for x in ledger if x['phase'] == 'build' and ((first.system == 'tyson' and (x['system'] == 'tyson' or x['component'] == 'guides')) or (first.system == 'holyfield' and x['system'] == 'holyfield' and x['operation'] == 'none_required'))]
    wb = Workbook(); ws = wb.active; ws.title = 'Run'
    q = wb.create_sheet('Questions'); f = wb.create_sheet('Facts')
    q.append(['id','tier','bucket','question','answer','correct','fact share','abstained','errored','llm calls','tool calls','input tokens','output tokens','retrieval $','retrieval s','answering $','answering s','total $','total s','gold docs','cited docs'])
    f.append(['question id','fact id','fact text','matched','method'])
    splits = []
    for r in records:
        p = packets[r.question_id]; s = scores[r.question_id]
        trace = json.loads(Path(r.trace_path).read_text()) if r.trace_path else None
        split = stage_split(r, trace, cfg['pricing_per_mtok']) if trace else (r.cost_usd, r.latency_s, 0, 0)
        splits.append(split)
        q.append([r.question_id,s['tier'],s['bucket'],p['question_text'],(r.answer if isinstance(r.answer, str) else json.dumps(r.answer, ensure_ascii=False)),int(s['correct']),float(s['partial']),int(s['abstained']),int(s['errored']),r.llm_calls,r.tool_calls,r.input_tokens,r.output_tokens,*split,r.cost_usd,r.latency_s,', '.join(sorted({x.split('#')[0] for x in required_evidence(p)})),', '.join(r.citations)])
        for fact in p.get('required_facts', []):
            v = verdicts.get((r.question_id, fact['fact_id']), {})
            matched = v.get('matched', '')
            f.append([r.question_id,fact['fact_id'],fact['fact_preview'],('yes' if matched.lower() in ('true','1','yes') else 'no') if matched else '',v.get('method','')])
    n = len(records)
    for row in [('dataset',dataset),('system',first.system),('rung',first.rung),('answer model',first.model),('judge model',cfg['models']['judge']),('questions',n),('fully correct',sum(int(scores[r.question_id]['correct']) for r in records)),('mean fact share',mean(float(scores[r.question_id]['partial']) for r in records)),('abstained',sum(r.abstained for r in records)),('errored',sum(bool(r.error) for r in records))]: ws.append(row)
    ws.append([]); ws.append(['stage','total $','total s','mean $/q','median s/q'])
    c = sum(x['cost_usd'] for x in corpus); t = sum(x['wall_s'] for x in corpus)
    ws.append(['corpus',c,t,c/n,None])
    for label, i in [('retrieval',0),('answering',2)]:
        cost = sum(x[i] for x in splits); times = [x[i+1] for x in splits]
        ws.append([label,cost,sum(times),cost/n,median(times)])
    ws.append([]); ws.append(['Notes']); ws.append(['Corpus: one-time build ledger costs and wall time; Tyson includes index and shared guides; Holyfield requires no corpus build.'])
    ws.append(['Retrieval: everything before the final answer call, including tool execution and question overhead. Answering: the final call (E9 last step; R3G raw response, priced by model).'])
    ws.append(['Corpus time is one-time setup; median seconds per question is not applicable.'])
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); wb.save(out)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--run',required=True); p.add_argument('--out',required=True); p.add_argument('--scores')
    a = p.parse_args(); build(a.dataset,a.run,a.out,a.scores)

if __name__ == '__main__': main()
