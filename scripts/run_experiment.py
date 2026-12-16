#!/usr/bin/env python3
"""Run a QuantLab experiment from a YAML config file."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import click
import yaml


def _stdout_log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    click.echo(f"[{timestamp}] {message}")


@click.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--verbose", "-v", is_flag=True, default=False)
@click.option("--max-examples", type=int, default=None, help="Override max_examples")
@click.option("--output-dir", type=str, default=None, help="Override output base_dir")
@click.option("--paper-profile", is_flag=True,
              help="Apply H.3 settings to a direct single-stage config (see docs/PAPER_PROTOCOL.md).")
@click.option("--seed", type=int, default=None,
              help="External evaluation/sampling seed (required with --paper-profile).")
@click.option("--budget", type=click.Choice(["4096", "8192", "32768"]), default=None,
              help="Generated-token budget with --paper-profile (default 32768).")
@click.option("--write-config", type=click.Path(), default=None,
              help="Write the resolved config and exit without loading models.")
@click.option(
    "--staged/--no-staged",
    default=None,
    help="Run pipeline in waves (all examples stage 0, then stage 1, …). "
    "Overrides YAML staged_execution when set.",
)
@click.option("--resume-run-id", type=str, default=None)
@click.option(
    "--resume-after-wave",
    type=int,
    default=None,
    help="Staged: last wave that fully finished for all examples (continue at N+1). "
    "Omit with --resume-run-id to auto-detect from the latest trace_checkpoints/ "
    "(including a wave interrupted mid-stage). Non-staged: omit; uses traces.jsonl.",
)
@click.option(
    "--staged-batch-size",
    type=int,
    default=None,
    help="Override staged_batch_size (--staged / YAML staged_execution): vLLM micro-batch per wave "
    "(>=2 bundles prompts in one LLM.generate; traces unchanged, batch-degraded timings).",
)
def main(
    config_path: str,
    verbose: bool,
    max_examples: int | None,
    output_dir: str | None,
    paper_profile: bool,
    seed: int | None,
    budget: str | None,
    write_config: str | None,
    staged: bool | None,
    resume_run_id: str | None,
    resume_after_wave: int | None,
    staged_batch_size: int | None,
) -> None:
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from quantlab.config.schema import ExperimentConfig

    raw = yaml.safe_load(Path(config_path).read_text())
    if paper_profile:
        from quantlab.config.paper import apply_paper_profile
        if seed is None:
            raise click.UsageError("--paper-profile requires an explicit --seed")
        try:
            raw = apply_paper_profile(raw, seed=seed,
                                      budget=32768 if budget is None else int(budget))
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    elif seed is not None or budget is not None:
        raise click.UsageError("--seed and --budget require --paper-profile")

    if max_examples is not None:
        raw.setdefault("benchmark", {})["max_examples"] = max_examples
    if output_dir is not None:
        raw.setdefault("output", {})["base_dir"] = output_dir
    if staged_batch_size is not None:
        raw["staged_batch_size"] = staged_batch_size

    config = ExperimentConfig.model_validate(raw)
    if write_config:
        Path(write_config).write_text(yaml.safe_dump(config.model_dump(), sort_keys=False))
        click.echo(f"Resolved config written: {write_config}")
        return
    from quantlab.runner import run_experiment
    if resume_after_wave is not None and resume_run_id is None:
        raise click.UsageError("--resume-after-wave requires --resume-run-id")
    use_staged = config.staged_execution if staged is None else staged
    run_id = run_experiment(
        config,
        verbose=verbose,
        staged_execution=staged,
        resume_run_id=resume_run_id,
        resume_after_wave=resume_after_wave,
    )
    _stdout_log(f"Run complete: {run_id}")


if __name__ == "__main__":
    main()
