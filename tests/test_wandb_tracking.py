from safegrid.training.tracking import _NoOpRun, wandb_run


def test_wandb_run_disabled():
    with wandb_run(project="test", enabled=False) as run:
        assert isinstance(run, _NoOpRun)
        run.log({"mae": 1.0})  # no-op


def test_wandb_run_noop_logs():
    run = _NoOpRun({"seed": 0})
    run.log({"rmse": 2.0})
    assert run.summary() == {}
