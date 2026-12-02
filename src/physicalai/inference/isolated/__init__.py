# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run a policy in an isolated worker process and exchange pickle-free messages with it.

Runtime adapters whose framework cannot share the Runtime interpreter load the model in a worker
started from a :mod:`physicalai.isolate` environment, then send it ``load``, ``predict`` and
``reset`` requests. :class:`IsolatedWorker` owns the host side; the worker script answers with
:func:`physicalai_inference_worker.serve`, which the worker imports by that name without
installing anything. The message contents belong to the adapter and its worker.

Examples:
    >>> from physicalai import isolate
    >>> prepared = isolate.prepare(ENVIRONMENT)  # doctest: +SKIP
    >>> with IsolatedWorker(prepared, INFER_WORKER) as worker:  # doctest: +SKIP
    ...     worker.hello(package="gr00t", version=isolate.locked_version(prepared.project, "gr00t"))
    ...     worker.request({"op": "load", "path": str(model_dir), "device": "cuda"})
    ...     action = worker.request({"op": "predict", "state": state})["action"]
"""

from ._host import WORKER_MODULE, IsolatedWorker, WorkerError
from .physicalai_inference_worker import ProtocolError

__all__ = ["WORKER_MODULE", "IsolatedWorker", "ProtocolError", "WorkerError"]
