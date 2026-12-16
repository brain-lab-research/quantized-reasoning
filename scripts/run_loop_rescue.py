#!/usr/bin/env python3
"""Execute direct W2A16 +L with online abort and a fresh FP16 fallback."""
from __future__ import annotations

import sys
from pathlib import Path

import click
import yaml


@click.command()
@click.argument("lowbit_config", type=click.Path(exists=True))
@click.argument("fallback_config", type=click.Path(exists=True))
@click.option("--seed", type=int, required=True, help="Externally supplied evaluation/sampling seed.")
@click.option("--budget", type=click.Choice(["4096", "8192", "32768"]), default="32768")
@click.option("--max-examples", type=int, default=None)
@click.option("--output-dir", type=click.Path(), default=None)
@click.option("--write-config", type=click.Path(), default=None,
              help="Write resolved policy configs without loading models.")
@click.option("--verbose", "-v", is_flag=True)
def main(lowbit_config, fallback_config, seed, budget, max_examples, output_dir, write_config, verbose):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from quantlab.loop_rescue_runner import prepare_loop_rescue_configs, run_loop_rescue

    try:
        lowbit, fallback = prepare_loop_rescue_configs(
            yaml.safe_load(Path(lowbit_config).read_text()),
            yaml.safe_load(Path(fallback_config).read_text()), seed=seed, budget=int(budget),
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if max_examples is not None:
        lowbit.benchmark.max_examples = max_examples
    if output_dir is not None:
        lowbit.output.base_dir = output_dir
        fallback.output.base_dir = output_dir
    if write_config:
        Path(write_config).write_text(yaml.safe_dump({
            "execution_policy": "online_loop_rescue",
            "lowbit_config": lowbit.model_dump(), "fallback_config": fallback.model_dump(),
        }, sort_keys=False))
        click.echo(f"Resolved loop-rescue config written: {write_config}")
        return
    click.echo(f"Run complete: {run_loop_rescue(lowbit, fallback, verbose=verbose)}")


if __name__ == "__main__":
    main()
