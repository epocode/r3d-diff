import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np


def file_info(path):
    exists = os.path.exists(path)
    info = {'path': path, 'exists': exists}
    if exists and os.path.isfile(path):
        info['size_bytes'] = os.path.getsize(path)
    return info


def load_split_info(memory_dir, split):
    path = os.path.join(memory_dir, '{}.npz'.format(split))
    info = file_info(path)
    if not info['exists']:
        return info

    with np.load(path) as data:
        for key in ['x', 'y', 'mu', 'residual']:
            if key in data:
                info['{}_shape'.format(key)] = list(data[key].shape)
        if 'metrics' in data:
            metrics = data['metrics'].astype(float).tolist()
            if len(metrics) >= 2:
                info['mae'] = metrics[0]
                info['mse'] = metrics[1]
        if 'residual' in data:
            residual = data['residual']
            info['residual_abs_mean'] = float(np.mean(np.abs(residual)))
            info['residual_std'] = float(np.std(residual))
    return info


def has_complete_memory(memory_dir):
    return all(os.path.isfile(os.path.join(memory_dir, '{}.npz'.format(split))) for split in ['train', 'val', 'test'])


def find_existing_oof_paths(checkpoints_root, memory_root):
    checkpoint_hits = []
    memory_hits = []
    for root, dirs, _ in os.walk(checkpoints_root):
        rel = os.path.relpath(root, checkpoints_root)
        haystack = rel.lower()
        if any(token in haystack for token in ['oof', 'fold', 'cross', 'cv']):
            checkpoint_hits.append(root)
        if len(checkpoint_hits) >= 50:
            break
    for root, dirs, _ in os.walk(memory_root):
        rel = os.path.relpath(root, memory_root)
        haystack = rel.lower()
        if any(token in haystack for token in ['oof', 'fold', 'cross', 'cv']):
            memory_hits.append(root)
        if len(memory_hits) >= 50:
            break
    return checkpoint_hits, memory_hits


def parse_range(text):
    start_s, end_s = text.split(':', 1)
    start = int(start_s)
    end = int(end_s)
    if start < 0 or end <= start:
        raise ValueError('invalid fold range {}'.format(text))
    return start, end


def build_fold_plan(train_windows, fold_ranges, fold_gap, checkpoint_root):
    coverage = np.zeros(train_windows, dtype=np.int64)
    folds = []
    for fold_id, item in enumerate(fold_ranges):
        start, end = parse_range(item)
        if end > train_windows:
            raise ValueError('fold end {} exceeds train_windows {}'.format(end, train_windows))
        coverage[start:end] += 1
        excluded_start = max(0, start - fold_gap)
        excluded_end = min(train_windows, end + fold_gap)
        excluded_n = excluded_end - excluded_start
        folds.append({
            'fold_id': fold_id,
            'holdout_start': start,
            'holdout_end': end,
            'holdout_n': end - start,
            'excluded_start': excluded_start,
            'excluded_end': excluded_end,
            'excluded_n': excluded_n,
            'train_n': train_windows - excluded_n,
            'checkpoint': os.path.join(checkpoint_root, 'fold_{}'.format(fold_id), 'checkpoint.pth'),
        })
        folds[-1]['checkpoint_exists'] = os.path.isfile(folds[-1]['checkpoint'])
    completed_folds = sum(1 for fold in folds if fold['checkpoint_exists'])
    return {
        'train_windows': train_windows,
        'fold_gap': fold_gap,
        'coverage_ok': bool(np.all(coverage == 1)),
        'missing_n': int(np.sum(coverage == 0)),
        'duplicated_n': int(np.sum(coverage > 1)),
        'completed_folds': completed_folds,
        'total_folds': len(folds),
        'folds': folds,
    }


def write_md(path, report):
    lines = []
    lines.append('# OOF Audit Readiness Report')
    lines.append('')
    lines.append('Generated: `{}`'.format(report['generated_at']))
    lines.append('')
    lines.append('## Status')
    lines.append('')
    lines.append('- Ready to run audit now: `{}`'.format(report['ready_to_run_audit_now']))
    lines.append('- Requires fold training confirmation: `{}`'.format(report['requires_fold_training_confirmation']))
    lines.append('- In-sample memory complete: `{}`'.format(report['insample_memory_complete']))
    lines.append('- OOF memory complete: `{}`'.format(report['oof_memory_complete']))
    lines.append('- OOF checkpoint hits: `{}`'.format(len(report['existing_oof_checkpoint_paths'])))
    lines.append('- OOF memory hits: `{}`'.format(len(report['existing_oof_memory_paths'])))
    lines.append('')
    lines.append('## Fold Plan')
    lines.append('')
    fold_plan = report['fold_plan']
    lines.append('- coverage ok: `{}`'.format(fold_plan['coverage_ok']))
    lines.append('- missing train windows: `{}`'.format(fold_plan['missing_n']))
    lines.append('- duplicated train windows: `{}`'.format(fold_plan['duplicated_n']))
    lines.append('- fold gap: `{}`'.format(fold_plan['fold_gap']))
    lines.append('- completed fold checkpoints: `{}/{}`'.format(
        fold_plan['completed_folds'], fold_plan['total_folds']
    ))
    lines.append('')
    for fold in fold_plan['folds']:
        lines.append(
            '- fold {fold_id}: holdout `[{holdout_start}:{holdout_end})`, '
            'holdout_n `{holdout_n}`, excluded `[{excluded_start}:{excluded_end})`, '
            'train_n `{train_n}`, checkpoint_exists `{checkpoint_exists}`, '
            'checkpoint `{checkpoint}`'.format(**fold)
        )
    lines.append('')
    lines.append('## In-Sample Memory')
    lines.append('')
    lines.append('Path: `{}`'.format(report['insample_memory_dir']))
    for split, info in report['insample_splits'].items():
        lines.append('')
        lines.append('### {}'.format(split))
        lines.append('')
        lines.append('- exists: `{}`'.format(info.get('exists')))
        if info.get('exists'):
            lines.append('- y shape: `{}`'.format(info.get('y_shape')))
            lines.append('- mu shape: `{}`'.format(info.get('mu_shape')))
            lines.append('- residual shape: `{}`'.format(info.get('residual_shape')))
            lines.append('- MSE: `{:.6f}`'.format(info.get('mse', float('nan'))))
            lines.append('- MAE: `{:.6f}`'.format(info.get('mae', float('nan'))))
            lines.append('- residual abs mean: `{:.6f}`'.format(info.get('residual_abs_mean', float('nan'))))
            lines.append('- residual std: `{:.6f}`'.format(info.get('residual_std', float('nan'))))
    lines.append('')
    lines.append('## Required Next Step')
    lines.append('')
    if report['ready_to_run_audit_now']:
        lines.append('Run `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh` with the OOF memory path.')
    else:
        lines.append('Create the OOF residual memory before running the audit.')
        lines.append('')
        lines.append('Protected training command after explicit confirmation:')
        lines.append('')
        lines.append('```bash')
        lines.append('DRY_RUN=1 bash scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh')
        lines.append('CONFIRM_OOF_TRAIN=1 GPU=<gpu_id> bash scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh')
        lines.append('```')
    lines.append('')
    lines.append('## Scripts')
    lines.append('')
    for script in report['required_scripts']:
        lines.append('- `{path}` exists=`{exists}`'.format(**script))
    lines.append('')
    lines.append('## Existing OOF-Like Paths')
    lines.append('')
    lines.append('Checkpoint paths:')
    if report['existing_oof_checkpoint_paths']:
        for item in report['existing_oof_checkpoint_paths']:
            lines.append('- `{}`'.format(item))
    else:
        lines.append('- none found')
    lines.append('')
    lines.append('Memory paths:')
    if report['existing_oof_memory_paths']:
        for item in report['existing_oof_memory_paths']:
            lines.append('- `{}`'.format(item))
    else:
        lines.append('- none found')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
        f.write('\n')


def parse_args():
    parser = argparse.ArgumentParser(description='Check readiness for the first R3D-Diff OOF residual audit.')
    parser.add_argument(
        '--insample_memory_dir',
        default='r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone',
    )
    parser.add_argument(
        '--oof_memory_dir',
        default='r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone',
    )
    parser.add_argument('--checkpoints_root', default='checkpoints')
    parser.add_argument('--memory_root', default='r3ddiff_memory')
    parser.add_argument('--output_json', default='r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.json')
    parser.add_argument('--output_md', default='r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.md')
    parser.add_argument('--fold_gap', type=int, default=0)
    parser.add_argument('--checkpoint_root', default='checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST')
    parser.add_argument(
        '--fold_range',
        action='append',
        default=None,
    )
    args = parser.parse_args()
    if args.fold_range is None:
        args.fold_range = ['0:8508', '8508:17016', '17016:25524', '25524:34033']
    return args


def main():
    args = parse_args()
    checkpoint_hits, memory_hits = find_existing_oof_paths(args.checkpoints_root, args.memory_root)
    required_scripts = [
        'scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh',
        'scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh',
        'scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh',
        'tools/audit_residual_bank_risk.py',
        'tools/export_oof_residual_memory.py',
        'tools/train_patchtst_oof_folds.py',
    ]
    insample_splits = {
        split: load_split_info(args.insample_memory_dir, split)
        for split in ['train', 'val', 'test']
    }
    train_windows = insample_splits['train'].get('y_shape', [0])[0] if insample_splits['train'].get('exists') else 0
    report = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'insample_memory_dir': args.insample_memory_dir,
        'oof_memory_dir': args.oof_memory_dir,
        'insample_memory_complete': has_complete_memory(args.insample_memory_dir),
        'oof_memory_complete': has_complete_memory(args.oof_memory_dir),
        'insample_splits': insample_splits,
        'fold_plan': build_fold_plan(train_windows, args.fold_range, args.fold_gap, args.checkpoint_root),
        'required_scripts': [file_info(path) for path in required_scripts],
        'existing_oof_checkpoint_paths': checkpoint_hits,
        'existing_oof_memory_paths': memory_hits,
    }
    report['ready_to_run_audit_now'] = bool(report['insample_memory_complete'] and report['oof_memory_complete'])
    report['requires_fold_training_confirmation'] = not report['oof_memory_complete']

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    write_md(args.output_md, report)
    print('wrote {}'.format(args.output_json))
    print('wrote {}'.format(args.output_md))
    print('ready_to_run_audit_now={}'.format(report['ready_to_run_audit_now']))
    print('requires_fold_training_confirmation={}'.format(report['requires_fold_training_confirmation']))


if __name__ == '__main__':
    main()
