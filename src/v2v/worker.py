"""What a batch worker process runs. Kept free of heavy imports to save memory."""

from v2v.config import Config


def run_config(data: dict) -> dict:
    from v2v.metrics.summary import summarise
    from v2v.sim.runner import simulate
    cfg = Config.model_validate(data)
    return summarise(cfg, simulate(cfg)) | {"config": cfg.digest()}


def run_chunk(configs: list[dict]) -> list[dict]:
    return [run_config(c) for c in configs]
