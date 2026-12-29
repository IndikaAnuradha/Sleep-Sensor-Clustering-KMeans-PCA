"""Command-line workflow for data or a synthetic demonstration."""

import argparse
from pathlib import Path

from .clustering import Config, DEFAULT_FEATURES, fit_clustering, read_dataset
from .demo import synthetic_dataset
from .workflow import export_results


def build_parser():
    p = argparse.ArgumentParser(description="Exploratory K-means sleep-sensor clustering.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Authorized CSV file.")
    group.add_argument("--demo", action="store_true", help="Use artificial demonstration data.")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES))
    p.add_argument("--clusters", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-init", type=int, default=5)
    p.add_argument("--scale", action="store_true", help="Standardize features before PCA and K-means.")
    p.add_argument("--cluster-space", choices=["features", "pca"], default="features")
    p.add_argument("--max-plot-points", type=int, default=10000)
    p.add_argument("--interactive", action="store_true", help="Write optional interactive Plotly 3D HTML.")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    try:
        if args.max_plot_points < 1:
            raise ValueError("--max-plot-points must be positive.")
        cfg = Config(tuple(args.features), args.clusters, args.seed, args.n_init,
                     args.scale, args.cluster_space)
        if args.interactive:
            if len(cfg.features) != 3:
                raise ValueError("--interactive requires three features.")
            import plotly  # Check optional dependency before writing outputs.
        if args.demo:
            data = synthetic_dataset(seed=args.seed)
            source = "synthetic demonstration; not real sensor measurements"
        else:
            data = read_dataset(args.input)
            source = "user-provided CSV"
        result = fit_clustering(data, cfg)
        metadata = export_results(result, args.output_dir, args.max_plot_points,
                                  args.interactive, source)
        print(f"Clustered {metadata['records']} records.")
        print(result.centers.to_string(index=False))
        print(f"Results: {args.output_dir}")
        return 0
    except (ValueError, ImportError, OSError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
