"""On the device: compile the encoders from export.py for its NPU, and time them.

  compile.py out/encoder_663.onnx ... model/npu/

Writes encoder_663_ctx.onnx and its .bin, which `serve-npu` loads in seconds; compiling takes one to two minutes each.
Needs onnxruntime-qnn. HTP_ARCH and SOC_MODEL default to the QCS6490 (68, 35)."""
import os, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, onnxruntime_qnn as qnn

*models, out = sys.argv[1:]
assert models, __doc__
Path(out).mkdir(parents=True, exist_ok=True)
ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
device = [d for d in ort.get_ep_devices() if d.ep_name == qnn.get_ep_name()][-1:]
for model in models:
    target = Path(out) / f"{Path(model).stem}_ctx.onnx"
    assert not target.exists(), f"{target} already exists"
    o = ort.SessionOptions()
    o.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    o.add_session_config_entry("ep.context_enable", "1")
    o.add_session_config_entry("ep.context_embed_mode", "0")
    o.add_session_config_entry("ep.context_file_path", str(target))
    o.add_provider_for_devices(device, {
        "backend_path": qnn.get_qnn_htp_path(), "htp_arch": os.environ.get("HTP_ARCH", "68"), "soc_model": os.environ.get("SOC_MODEL", "35"),
        "htp_performance_mode": "burst", "rpc_control_latency": "100", "htp_graph_finalization_optimization_mode": "3"})
    t = time.time()
    s = ort.InferenceSession(model, o)
    x, ms = np.full(s.get_inputs()[0].shape, -10, np.float32), []
    print(f"{target.name}: compiled in {time.time() - t:.0f} s", flush=True)
    for _ in range(25):
        t = time.perf_counter()
        s.run(None, {"x": x})
        ms.append(1e3 * (time.perf_counter() - t))
    print(f"{target.name}: {np.median(ms[5:]):.1f} ms per window")
