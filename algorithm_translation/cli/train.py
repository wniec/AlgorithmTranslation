"""Train the state translator with reinforcement learning.

    uv run train --ppo  PSO CMAES [options]
    uv run train --grpo PSO CMAES [options]

The learning algorithm must be chosen explicitly:

* ``--ppo``: on-policy PPO with a learned critic (``train_ppo.py``);
* ``--grpo``: critic-free GRPO with group-relative advantages (``train_grpo.py``).

Both share the environment, reward, CLI options and checkpoint format; the
remaining options are passed to the chosen trainer. ``train --ppo --help`` /
``train --grpo --help`` list them.
"""

from __future__ import annotations

import argparse
import sys

from algorithm_translation.cli import make_parser, train_grpo, train_ppo

TRAINERS = {"ppo": train_ppo, "grpo": train_grpo}


def _selector() -> argparse.ArgumentParser:
    p = make_parser(
        prog="train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
        allow_abbrev=False,  # never mistake a trainer option for --ppo/--grpo
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ppo", dest="trainer", action="store_const", const="ppo",
                   help="train with PPO")
    g.add_argument("--grpo", dest="trainer", action="store_const", const="grpo",
                   help="train with GRPO")
    return p


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    selector = _selector()
    known, rest = selector.parse_known_args(argv)
    if known.trainer is None:
        if {"-h", "--help"} & set(rest):
            selector.print_help()
            return
        selector.error("choose the learning algorithm: --ppo or --grpo")
    TRAINERS[known.trainer].main(rest, prog=f"train --{known.trainer}")


if __name__ == "__main__":
    main()
