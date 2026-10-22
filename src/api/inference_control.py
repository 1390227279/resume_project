"""Cooperative cancellation: finish the current generate, skip subsequent calls."""
import threading
import asyncio
from contextlib import contextmanager

class InferenceControl:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}

    @contextmanager
    def job(self, job_id):
        state = {"cancelled":False, "done":False}
        with self.lock:
            self.jobs[job_id] = state
        try:
            yield
        finally:
            with self.lock:
                state["done"] = True
                # No candidate content stored; bound terminal control entries.
                for key in list(self.jobs):
                    if key != job_id and self.jobs[key]["done"]:
                        self.jobs.pop(key, None)

    def check(self, job_id):
        with self.lock:
            if self.jobs.get(job_id, {}).get("cancelled"):
                raise ValueError("TASK_CANCELLED")

    def cancel(self, job_id):
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id]["cancelled"] = True

    def done(self, job_id):
        with self.lock:
            return self.jobs.get(job_id, {}).get("done", True)


async def controlled_inference(control, job_id, function, *args):
    with control.job(job_id):
        worker = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            control.cancel(job_id)
            await asyncio.gather(worker, return_exceptions=True)
            raise
