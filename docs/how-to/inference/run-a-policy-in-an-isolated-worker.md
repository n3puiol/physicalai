# Run a Policy in an Isolated Worker

Use this when a policy's framework cannot share the Runtime interpreter, for example because it pins another
Torch or Transformers version. The Runtime adapter stays in the Runtime process; the framework runs in a worker
started from a locked [`physicalai.isolate`](../../development/design/shared-environments.md) environment, and
the two exchange pickle-free NumPy messages. This works on a deployment host without `physicalai-train`.

## 1. Write the worker

The worker is a script inside your plugin package. It imports the framework and answers `load`, `predict`, and
`reset` with `physicalai_inference_worker.serve`. Runtime makes that module importable in the worker, so the
worker environment needs nothing installed for it; it uses only the standard library and NumPy and runs on
Python 3.10 and later.

```python
# my_plugin/_infer_worker.py
import physicalai_inference_worker as worker

policy = None


def load(message):
    global policy
    from my_framework import Policy  # Imported only inside the worker environment.

    policy = Policy.from_pretrained(message["path"], device=message["device"])
    return {"device": str(policy.device)}


def predict(message):
    return {"action": policy.predict(message["state"], message["images"], message["task"])}


def reset(message):
    policy.reset()


raise SystemExit(worker.serve({"load": load, "predict": predict, "reset": reset}, package="my-framework"))
```

Handler results and requests may hold dictionaries, lists, strings, numbers, and NumPy arrays of numeric or
boolean dtype. An exception in a handler is raised on the host as `WorkerError`; the worker keeps serving.

## 2. Start it from the adapter

```python
from importlib import resources

from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.isolated import IsolatedWorker

ENVIRONMENT = isolate.Environment(source=isolate.BundledProject(resources.files("my_plugin") / "env"))
WORKER = resources.files("my_plugin") / "_infer_worker.py"


class MyAdapter(RuntimeAdapter):
    def load(self, model_path):
        prepared = isolate.prepare(ENVIRONMENT)
        self._worker = IsolatedWorker(prepared, WORKER)
        self._worker.hello(package="my-framework", version=isolate.locked_version(prepared.project, "my-framework"))
        self._worker.request({"op": "load", "path": str(model_path), "device": self.device})

    def predict(self, inputs):
        return {"action": self._worker.request({"op": "predict", **inputs})["action"]}

    def reset(self):  # Called by a manifest callback's on_reset() at each new episode.
        self._worker.request({"op": "reset"})

    def close(self):
        self._worker.close()

    input_names = property(lambda self: [])  # Runtime passes the structured observation unchanged.
    output_names = property(lambda self: ["action"])
```

`isolate.prepare` uses the `uv` executable of the `uv` Python package when it is installed, then `uv` on `PATH`.
To use an interpreter the operator manages instead, pass `isolate.ExternalInterpreter("python3")`; a bare name is
looked up on `PATH`. A worker that exits, or an interrupted request, closes the worker; `close()` asks it to exit
and stops it and its subprocesses after 30 seconds.

The package that the adapter loads is written by the exporter on the training side; see Physical AI Studio's
engine documentation.
