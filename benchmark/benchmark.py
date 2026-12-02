"""Unified CLI entry point; implementation lives in nptbench modules."""
import os
from nptbench.cli import parse_args
from nptbench.process import experiment_fingerprint
from nptbench.scan import scan
from nptbench.worker import worker


def main():
    args = parse_args()
    if args.command == 'worker':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        args.experiment_fingerprint = args.experiment_fingerprint or experiment_fingerprint(args)
        worker(args)
    else:
        scan(args)


if __name__ == '__main__':
    main()
