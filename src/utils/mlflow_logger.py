import os
from contextlib import contextmanager

import mlflow


def set_tracking_uri(uri):
    mlflow.set_tracking_uri(uri)


def set_experiment(name):
    mlflow.set_experiment(name)


@contextmanager
def start_run(run_name=None, nested=False):
    with mlflow.start_run(run_name=run_name, nested=nested):
        yield


def log_params(params):
    if params is None:
        return
    mlflow.log_params(params)


def log_metrics(metrics):
    if metrics is None:
        return
    mlflow.log_metrics(metrics)


def log_artifact_if_exists(path, artifact_path=None):
    if path and os.path.exists(path):
        mlflow.log_artifact(path, artifact_path=artifact_path)
