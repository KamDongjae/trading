"""Train a frozen Binance V3 candidate in a new isolated directory."""

import argparse
from pathlib import Path
import sys

import prob_model as pm
from v3_model_guard import STAGED, stage_candidate
from v3_validate import output_path, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--holdout-days', type=int, default=60)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    try:
        history = args.history.resolve(strict=True)
        if (not history.is_dir() or not all((history / name).is_file() for name in ('_symbols.json', '_subtypes.json'))
                or not any(history.glob('binance_*_1h.csv'))):
            raise ValueError('history must contain V3 universe metadata and candle files')
        if args.threads < 1 or args.holdout_days < 30:
            raise ValueError('threads must be positive and holdout-days must be at least 30')
        workdir = output_path(args.workdir, [history, Path(pm.BASE_DIR), Path(pm.MODEL_DIR)])
        from threadpoolctl import threadpool_limits

        workdir.mkdir()
        with threadpool_limits(limits=args.threads):
            result = stage_candidate(history, args.holdout_days, candidate_root=workdir / 'candidates', log_training=False)
        write_json(workdir / 'stage_result.json', result)
        print(result['status'])
        return {STAGED: 0, 'REJECTED': 2}.get(result['status'], 3)
    except (OSError, ValueError, ImportError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
