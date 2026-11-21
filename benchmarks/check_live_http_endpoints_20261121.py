"""Check QIN localhost model discovery, health, status, and idle cancel."""
import json, urllib.request, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def call(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request("http://127.0.0.1:8261"+path,data=data,method="GET" if data is None else "POST",headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=10) as response:return response.status,json.load(response)
def main():
    health=call("/health"); status=call("/api/status"); models=call("/v1/models"); cancel=call("/api/cancel",{})
    s=status[1]; m=s["weight_memory"]
    assert all(result[0]==200 for result in (health,status,models,cancel))
    assert health[1]["ok"] and s["engine"]=="qin_native" and s["ready"] and not s["busy"]
    assert s["server"]["host"]=="127.0.0.1" and s["server"]["port"]==8261
    assert not cancel[1]["cancel_requested"]
    assert any(x["id"]=="huihui_ai/Qwen3.8-abliterated:27b" for x in models[1]["data"])
    assert 0<m["host_resident_bytes"]<=m["host_budget_bytes"]
    assert 0<m["gpu_resident_bytes"]<=m["gpu_budget_bytes"]
    fields=("kernel_backend","host_resident_bytes","host_budget_bytes","gpu_resident_bytes","gpu_budget_bytes","source_fetch_bytes","host_to_device_bytes","fused_rows","source_counter_is_physical_disk_io")
    receipt={"schema":"qin.live_http_acceptance.v1","checked_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "health":health[1],"models":models[1],"idle_cancel":cancel[1],
             "model":s["model"],"engine":s["engine"],"server":s["server"],
             "weight_memory":{key:m[key] for key in fields},"passed":True}
    dest=ROOT/"benchmarks"/"results"/"qin_live_http_endpoints_20261121.json"
    if dest.exists():raise FileExistsError(dest)
    dest.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt),flush=True)
if __name__=="__main__":main()
