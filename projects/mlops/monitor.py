"""Aggregate operational health metrics; never record inference inputs or identifiers."""
from threading import Lock
from time import perf_counter
from projects.mlops.app import app

class Monitor:
    def __init__(self):
        self._lock=Lock();self.requests=0;self.failures=0;self.total_latency_ms=0.0
    def record(self, elapsed_ms, status):
        with self._lock:
            self.requests+=1;self.failures+=int(status>=400);self.total_latency_ms+=elapsed_ms
    def snapshot(self):
        with self._lock:
            return {"requests":self.requests,"failures":self.failures,
                    "average_latency_ms":round(self.total_latency_ms/self.requests,3) if self.requests else 0.0}
monitor=Monitor()

@app.middleware("http")
async def count_predictions(request, call_next):
    start=perf_counter();status=500
    try:
        response=await call_next(request);status=response.status_code;return response
    finally:
        if request.url.path=="/predict":
            monitor.record((perf_counter()-start)*1000,status)

@app.get("/metrics")
def metrics(): return monitor.snapshot()
