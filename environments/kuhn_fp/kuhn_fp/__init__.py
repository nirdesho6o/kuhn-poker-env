"""kuhn_fp: the verifiers environment loads lazily, so the Kaggle trainer, which only
needs kuhn_fp.prompts, runs without verifiers installed."""

__all__ = ["KuhnFPEnv", "KuhnFPTaskset"]


def load_environment(**kwargs):
    """Entry point for the Prime Intellect Environments Hub (`prime env install kuhn-fp`).
    Keyword arguments are KuhnFPEnvConfig fields, e.g. opponent="pool",
    opponent_path="pool.jsonl", model_seat=-1. verifiers v1 can also load the env as a
    plugin by id ("kuhn-fp"), through the classes exported in __all__."""
    from kuhn_fp.taskset import KuhnFPEnv, KuhnFPEnvConfig

    kwargs.setdefault("taskset", {"id": "kuhn-fp"})
    return KuhnFPEnv(KuhnFPEnvConfig(**kwargs))


def __getattr__(name):
    if name in __all__:
        from kuhn_fp import taskset

        return getattr(taskset, name)
    raise AttributeError(f"module 'kuhn_fp' has no attribute {name!r}")
