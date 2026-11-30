"""Offline HTP compile check on an x86-64 host (no phone): the QNN HTP backend of the
onnxruntime-qnn wheel prepares graphs for a given HTP arch (v81 = SM8850) without a DSP, so
"Failed to finalize QNN graph" can be reproduced here WITH the QNN log that says why.

Weightless templates get random fp16 weights (values do not matter for the compile).

  python qnn_offline_check.py --templates DIR [--parts vunet_0,vunet_4] [--htp-arch 81] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn


def fill_weights(templates, part, out):
    m = json.load(open(os.path.join(templates, part + ".map.json")))
    rng = np.random.default_rng(0)
    w = (rng.standard_normal(m["total_bytes"] // 2, dtype=np.float32) * 0.02).astype(np.float16)
    w.tofile(os.path.join(out, m["weights_file"]))
    src = os.path.join(templates, part + ".template.onnx")
    dst = os.path.join(out, part + ".onnx")
    with open(src, "rb") as a, open(dst, "wb") as b:
        b.write(a.read())
    return dst


def ctx_info(ctx):
    """EPContext attributes: max_size (spill-fill bytes, with --spill-fill) and the context binary size."""
    import onnx
    out = []
    for n in onnx.load(ctx, load_external_data=False).graph.node:
        if n.op_type != "EPContext":
            continue
        at = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        cache = at.get("ep_cache_context", b"")
        cache = cache.decode() if isinstance(cache, bytes) else str(cache)
        binf = os.path.join(os.path.dirname(ctx), cache)
        size = os.path.getsize(binf) // 2**20 if os.path.isfile(binf) else -1
        out.append(f"bin {size} MB spill_fill {at.get('max_size', 'n/a') if not isinstance(at.get('max_size'), int) else at['max_size'] // 2**20} MB")
    return "; ".join(out) or "no EPContext"


def session_options(ctx_path, verbose):
    so = ort.SessionOptions()
    so.log_severity_level = 0 if verbose else 2
    so.add_session_config_entry("ep.context_enable", "1")
    so.add_session_config_entry("ep.context_file_path", ctx_path)
    so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return so


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", required=True)
    ap.add_argument("--models", help="dir of full .onnx parts (with weights) instead of templates")
    ap.add_argument("--parts", default="")
    ap.add_argument("--htp-arch", default="81")
    ap.add_argument("--soc-model", default="SM8850")
    ap.add_argument("--out", default="qnn_check")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--spill-fill", action="store_true",
                    help="enable_htp_spill_fill_buffer=1: the EPContext node gets max_size (spill-fill bytes)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    opts = {"backend_path": qnn.get_qnn_htp_path(), "htp_arch": a.htp_arch,
            "enable_htp_fp16_precision": "1", "htp_performance_mode": "burst"}
    if a.soc_model:
        opts["soc_model"] = a.soc_model
    if a.spill_fill:
        opts["enable_htp_spill_fill_buffer"] = "1"
    print("onnxruntime", ort.__version__, "onnxruntime-qnn", qnn.__version__, opts, flush=True)
    src = a.models or a.templates
    parts = [p for p in a.parts.split(",") if p] or sorted(
        {f.split(".")[0] for f in os.listdir(src) if f.startswith(("unet_", "vunet_")) and f.endswith(".onnx")},
        key=lambda s: int(s.split("_")[1]))
    results = {}
    for p in parts:
        model = os.path.join(a.models, p + ".onnx") if a.models else fill_weights(a.templates, p, a.out)
        ctx = os.path.join(a.out, p + "_ctx.onnx")
        res_file = os.path.join(a.out, p + ".result")
        t0 = time.time()
        print(f"===== {p}: compile", flush=True)
        pid = os.fork()   # one process per part: its peak RSS (wait4) = the compile's memory
        if pid == 0:
            code = 1
            try:
                ort.register_execution_provider_library("QNNExecutionProvider", qnn.get_library_path())
                devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
                so = session_options(ctx, not a.quiet)
                if devs:
                    so.add_provider_for_devices(devs[:1], opts)
                    ort.InferenceSession(model, sess_options=so)
                else:
                    ort.InferenceSession(model, sess_options=so, providers=[("QNNExecutionProvider", opts)])
                msg, code = "OK", 0
            except Exception as e:
                msg = "FAIL " + str(e)[:300]
            open(res_file, "w").write(msg)
            sys.stdout.flush()
            os._exit(code)
        _, status, ru = os.wait4(pid, 0)
        msg = open(res_file).read() if os.path.exists(res_file) else f"CRASH status {status}"
        results[p] = f"{msg.split(' ')[0]} {time.time() - t0:.0f}s peak {ru.ru_maxrss // 1024} MB" + (
            "" if msg.startswith("OK") else " " + msg[5:])
        if os.path.exists(ctx):
            results[p] += f" ctx {ctx_info(ctx)}"
        print(f"===== {p}: {results[p]}", flush=True)
        for f in [p + ".result"] + ([] if a.models else
                  [p + ".onnx", json.load(open(os.path.join(a.templates, p + ".map.json")))["weights_file"]]):
            try:
                os.remove(os.path.join(a.out, f))
            except OSError:
                pass
    print("\nSUMMARY")
    for p, r in results.items():
        print(f"  {p}: {r}")
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
