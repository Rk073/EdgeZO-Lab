from __future__ import annotations

import argparse
import json

from .budget import TransformerSpec, estimate_transformer_footprint
from .scheduler import choose_schedule, load_profiles


def _spec_from_args(args: argparse.Namespace) -> TransformerSpec:
    return TransformerSpec(
        n_params=args.params,
        quant_bits=args.bits,
        context_tokens=args.context,
        hidden_size=args.hidden_size,
        n_layers=args.layers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="edgezo")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_budget = sub.add_parser("budget", help="Estimate a transformer inference footprint")
    p_budget.add_argument("--params", type=int, required=True)
    p_budget.add_argument("--bits", type=int, default=4)
    p_budget.add_argument("--context", type=int, default=2048)
    p_budget.add_argument("--hidden-size", type=int, default=4096)
    p_budget.add_argument("--layers", type=int, default=32)

    p_sched = sub.add_parser("schedule", help="Choose a heuristic ZO budget for a device profile")
    p_sched.add_argument("--profile", required=True)
    p_sched.add_argument("--profile-name", required=True)
    p_sched.add_argument("--params", type=int, required=True)
    p_sched.add_argument("--bits", type=int, default=4)
    p_sched.add_argument("--context", type=int, default=2048)
    p_sched.add_argument("--hidden-size", type=int, default=4096)
    p_sched.add_argument("--layers", type=int, default=32)

    args = parser.parse_args()
    spec = _spec_from_args(args)

    if args.cmd == "budget":
        print(json.dumps(estimate_transformer_footprint(spec).__dict__, indent=2))
    elif args.cmd == "schedule":
        profiles = load_profiles(args.profile)
        if args.profile_name not in profiles:
            raise SystemExit(f"Unknown profile: {args.profile_name}")
        print(json.dumps(choose_schedule(profiles[args.profile_name], spec).__dict__, indent=2))

if __name__ == "__main__":
    main()
