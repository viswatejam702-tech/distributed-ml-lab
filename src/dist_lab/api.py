"""
Live FastAPI Web Service & Interactive UI for Distributed ML Systems Lab.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .profiler import TrainingWorkloadConfig, profile_single_device_baseline
from .reliability import verify_interruption_recovery_parity

ROOT_DIR = Path(__file__).resolve().parents[2]
app = FastAPI(title="Distributed ML Systems Lab API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "distributed-ml-lab", "version": "0.1.0"}


@app.get("/study/latest")
def latest_study() -> dict[str, Any]:
    json_path = ROOT_DIR / "experiments" / "dist_results.json"
    rep_path = ROOT_DIR / "reports" / "PERFORMANCE_REPORT.md"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Persisted dist_results.json not found")
    return {
        "results": json.loads(json_path.read_text(encoding="utf-8")),
        "report_markdown": rep_path.read_text(encoding="utf-8") if rep_path.exists() else None,
    }


@app.post("/benchmark/live-profile")
def live_profile() -> dict[str, Any]:
    cfg = TrainingWorkloadConfig(steps=4, batch_size=8, num_samples=64, d_model=64, n_layers=2)
    return profile_single_device_baseline(cfg, trace_out=None)


@app.post("/benchmark/live-recovery")
def live_recovery() -> dict[str, Any]:
    cfg = TrainingWorkloadConfig(steps=6, batch_size=8, num_samples=64, d_model=64, n_layers=2)
    with tempfile.TemporaryDirectory() as tmp:
        return verify_interruption_recovery_parity(cfg, work_dir=Path(tmp), interrupt_after_step=3)


@app.get("/")
def dashboard() -> HTMLResponse:
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Distributed ML Systems Lab</title>
<style>
body{background:#050505;color:#F5F5F5;font-family:Inter,system-ui,sans-serif;margin:0;padding:32px}
.card{background:#0B0B0C;border:1px solid #222;border-radius:12px;padding:20px;margin-bottom:20px}
.accent{color:#FF6A00} button{background:#FF6A00;color:#050505;border:none;padding:10px 16px;border-radius:8px;font-weight:700;cursor:pointer;margin:4px}
pre{background:#171717;padding:14px;border-radius:8px;overflow:auto;color:#C9CDD2;font-size:13px;max-height:540px}
</style></head><body>
<h1>Distributed <span class="accent">ML Systems Lab</span></h1>
<p style="color:#929292">PyTorch profiler telemetry, optimization ablations, Gloo DDP/sharding parity, and SHA-256 fault recovery.</p>
<div class="card">
  <button onclick="callApi('/study/latest','GET')">Load Full Systems Benchmark + DDP Results</button>
  <button onclick="callApi('/benchmark/live-profile','POST')">Run Live PyTorch Profiler</button>
  <button onclick="callApi('/benchmark/live-recovery','POST')">Run Live Interruption-Recovery Parity</button>
  <a href="/docs" style="color:#FF7A1A;margin-left:10px">API Docs &rarr;</a>
</div>
<div class="card"><pre id="out">Loading persisted systems benchmark...</pre></div>
<script>
async function callApi(url,method){
  document.getElementById('out').textContent='Executing PyTorch systems workload...';
  const r=await fetch(url,{method});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}
callApi('/study/latest','GET');
</script></body></html>"""
    return HTMLResponse(content=html)
