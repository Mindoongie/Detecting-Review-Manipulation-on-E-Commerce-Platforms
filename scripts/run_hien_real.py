"""Reproduce TV4 stages 1/2 on YelpZip; never extract Test features."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import _bootstrap  # noqa
import pandas as pd
import numpy as np
import yaml

from drm.config import PROJECT_ROOT
from drm.io import read_table
from drm.stages.groups import MiningConfig, mine_group_versions
from temporal_split import temporal_train_val_test_split, save_split_assignments, verify_no_leakage


def main():
    root = PROJECT_ROOT
    out = root / 'outputs/hien_real'
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((root / 'config/config_yelpzip.yaml').read_text(encoding='utf-8'))
    reviews = read_table(root / 'data/interim/yelpzip', 'reviews')
    # Split only identifiers/timestamps: do not inspect held-out labels/content.
    tr, va, te, info = temporal_train_val_test_split(
        reviews[['review_id', 'timestamp']],
        **{k: cfg['split'][k] for k in ['train_ratio', 'val_ratio', 'test_ratio', 'snapshot_freq', 'align_boundary']})
    assert verify_no_leakage(tr, va, te)
    save_split_assignments(tr, va, te, str(out / 'split_assignments.csv'))
    train_end, val_end = tr.timestamp.max(), va.timestamp.max()
    dev = reviews[reviews.timestamp <= val_end].drop(columns=['label', 'label_raw', 'text'], errors='ignore')
    jsonl = dev[['review_id', 'user_id', 'product_id', 'timestamp', 'rating']].copy()
    jsonl['timestamp'] = jsonl.timestamp.dt.strftime('%Y-%m-%d')
    jsonl.to_json(out / 'reviews_train_val.jsonl', orient='records', lines=True, force_ascii=False)
    timings = {}

    def node(script, *args):
        started = time.perf_counter()
        subprocess.run(['node', str(root / script), *map(str, args)], check=True, cwd=root)
        timings[script + ':' + str(args[-1])] = round(time.perf_counter() - started, 3)

    node('src/temporal.mjs', '--input', out / 'reviews_train_val.jsonl', '--cutoff', train_end.strftime('%Y-%m-%d'), '--out', out / 'stage1_train')
    # B1 feature-only export for Validation, reusing the causal extractor (no Val EDA).
    subprocess.run(['node', '--input-type=module', '-e',
        "import fs from 'node:fs'; import {normalize,features,timestamp} from './src/temporal.mjs'; "
        "const rows=normalize(fs.readFileSync(process.argv[1],'utf8').trim().split('\\n').map(JSON.parse)); "
        "fs.writeFileSync(process.argv[2],JSON.stringify(features(rows,timestamp(process.argv[3]))));",
        str(out / 'reviews_train_val.jsonl'), str(out / 'b1_train_val.json'), val_end.strftime('%Y-%m-%d')], check=True, cwd=root)
    b1 = pd.read_json(out / 'b1_train_val.json')
    b1.merge(pd.concat([tr, va])[['review_id', 'split']], on='review_id', validate='one_to_one').to_csv(out / 'b1_temporal_train_val.csv', index=False)
    pipeline = yaml.safe_load((root / 'configs/pipeline.yaml').read_text(encoding='utf-8'))
    common = yaml.safe_load((root / 'configs/default.yaml').read_text(encoding='utf-8'))
    mining = {k: v for k, v in pipeline['stages']['groups'].items() if k not in ['enabled', 'tx_config']}
    source_hash = hashlib.sha256((root / 'data/raw/yelpzip/yelpzip_sub.csv').read_bytes()).hexdigest()
    cache_key = json.dumps({'sha256': source_hash, 'val_end': str(val_end), 'mining': mining, 'tx': common['mining'],
        'code_sha256': hashlib.sha256((root / 'src/drm/stages/groups.py').read_bytes() + (root / 'src/rmd/tv2/transactions.py').read_bytes()).hexdigest()}, sort_keys=True)
    group_file = out / 'group_versions.jsonl'
    cache = out / 'mining_cache_key.txt'
    started = time.perf_counter()
    if not group_file.exists() or not cache.exists() or cache.read_text() != cache_key:
        versions = mine_group_versions(dev, MiningConfig(**mining, tx=common['mining']), verbose=True)
        group_file.write_text(''.join(json.dumps(v) + '\n' for v in versions), encoding='utf-8')
        cache.write_text(cache_key)
    timings['reference_fpmax_seconds_including_cache_lookup'] = round(time.perf_counter() - started, 3)
    node('src/group-temporal.mjs', '--weekly', '--input', out / 'reviews_train_val.jsonl', '--groups', group_file,
         '--config', root / 'configs/temporal-stage2.json', '--cutoff', info['val_last_snapshot'].strftime('%Y-%m-%d') + 'T23:59:59.999Z', '--out', out / 'stage2_train_val')
    # Real-data future invariance: truncate both events and candidate versions at Train.
    train_json = jsonl[pd.to_datetime(jsonl.timestamp) <= train_end]
    train_json.to_json(out / 'reviews_train.jsonl', orient='records', lines=True)
    versions = [json.loads(s) for s in group_file.read_text().splitlines() if s.strip()]
    (out / 'groups_train.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in versions if pd.Timestamp(v['mined_through']).tz_localize(None) <= train_end), encoding='utf-8')
    node('src/group-temporal.mjs', '--weekly', '--input', out / 'reviews_train.jsonl', '--groups', out / 'groups_train.jsonl',
         '--config', root / 'configs/temporal-stage2.json', '--cutoff', info['train_last_snapshot'].strftime('%Y-%m-%d') + 'T23:59:59.999Z', '--out', out / 'stage2_train_check')
    full = pd.read_csv(out / 'stage2_train_val/review_temporal_group_features.csv')
    short = pd.read_csv(out / 'stage2_train_check/review_temporal_group_features.csv')
    cols = [c for c in short if c != 'snapshot_cutoff']
    pd.testing.assert_frame_equal(full[full.review_id.isin(tr.review_id)][cols].reset_index(drop=True), short[cols], check_dtype=False)
    joined = full.merge(pd.concat([tr, va])[['review_id', 'split']], on='review_id', validate='one_to_one')
    assert len(joined) == len(dev) and not set(joined.review_id) & set(te.review_id)
    assert joined.review_id.is_unique and set(joined.review_id) == set(b1.review_id)
    assert np.isfinite(joined.select_dtypes('number').to_numpy()).all()
    assert np.isfinite(b1.select_dtypes('number').to_numpy()).all()
    train_b1 = pd.read_csv(out / 'stage1_train/b1_temporal_features.csv')
    numeric = [col for col in train_b1.select_dtypes('number') if col not in ['user_id', 'product_id']]
    lookup = b1.set_index('review_id').loc[train_b1.review_id]
    np.testing.assert_allclose(train_b1[numeric].to_numpy(), lookup[numeric].to_numpy(), rtol=1e-10, atol=1e-10)
    joined.to_csv(out / 'temporal_group_train_val.csv', index=False)
    summary = {'dataset': 'real YelpZip subset', 'source_sha256': source_hash,
        'train_rows': len(tr), 'val_rows': len(va), 'test_rows_reserved': len(te),
        'train_end': str(train_end), 'val_end': str(val_end), 'test_features_computed': False,
        'group_source': 'TV1 reference FP-Max on TV2 transactions, not final TV2 FP-Growth',
        'group_versions': len(versions), 'protocol': 'weekly group features; conservative review-time B1 histories',
        'future_invariance_train': 'PASS', 'b1_future_invariance_train': 'PASS',
        'feature_alignment_and_finite_values': 'PASS', 'timings': timings,
        'split_results': {name: {'reviews': len(part), 'with_group': int((part.group_count > 0).sum()),
             'burst_flags': int(part.burst_flag.sum()), 'gd_missing': int(part.gd_missing.sum())}
             for name, part in joined.groupby('split')}}
    (out / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    daily = pd.read_csv(out / 'stage1_train/daily_counts.csv')
    weekly = pd.read_csv(out / 'stage1_train/weekly_counts.csv')
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, table, key, title in [(axes[0], daily, 'date', 'Daily reviews (Train only)'),
                                  (axes[1], weekly, 'week_start', 'Weekly reviews (Train only)')]:
        ax.plot(pd.to_datetime(table[key]), table.review_count, linewidth=0.8)
        ax.set(title=title, ylabel='Review count', xlabel='Date (UTC)')
        ax.grid(alpha=0.2)
    fig.savefig(out / 'train_temporal_eda.png', dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
