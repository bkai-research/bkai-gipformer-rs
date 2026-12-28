"""Turn the dynamic float encoder into fixed-length, 8-bit-weight / 16-bit-activation encoders for a Qualcomm NPU.

  export.py model/encoder.onnx calib/ out/ 311 503 663 999

calib/ holds a few dozen *.f32 files written by `gipformer-candle fbank calib/ a.wav ...` (speech of 1 to 10 s, varied speakers).
Each T is a window length in 10 ms frames; (T - 7) must be a multiple of 16. Needs numpy, onnx, onnxruntime.
Afterwards run compile.py on the device."""
import sys, tempfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper as nh
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

MELS, SILENCE = 80, -15.9424


def session(path, level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL, save=None):
    o = ort.SessionOptions()
    o.graph_optimization_level = level
    if save:
        o.optimized_model_filepath = str(save)
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def copy(protos):
    return [type(p).FromString(p.SerializeToString()) for p in protos]


def replace(graph, nodes):
    """Swap in `nodes`, dropping the ones nothing uses and the unused weights."""
    used, keep = {o.name for o in graph.output}, []
    for n in reversed(nodes):
        if set(n.output) & used:
            keep.append(n)
            used.update(inputs(n))
    keep, weights = copy(reversed(keep)), copy(i for i in graph.initializer if i.name in used)
    del graph.node[:], graph.initializer[:], graph.value_info[:]
    graph.node.extend(keep)
    graph.initializer.extend(weights)


def inputs(node):
    names = list(node.input)
    for a in node.attribute:
        if a.type == onnx.AttributeProto.GRAPH:
            names += [i for n in a.g.node for i in inputs(n)]
    return names


def fix_length(src, t, tmp):
    """Batch 1, t frames, x_lens baked in. Short audio is padded with silence, so no mask is needed."""
    m = onnx.load(src)
    g = m.graph
    g.input.remove(next(i for i in g.input if i.name == "x_lens"))
    g.output.remove(next(o for o in g.output if o.name == "encoder_out_lens"))
    g.initializer.append(nh.from_array(np.array([t], np.int64), "x_lens"))
    for dim, v in zip(g.input[0].type.tensor_type.shape.dim, (1, t, MELS)):
        dim.ClearField("dim_param")
        dim.dim_value = v
    m.ir_version = 9
    return m


def fold(m, x, tmp):
    """Compute everything that depends only on shapes, and inline If nodes whose condition is known."""
    g = m.graph
    del g.value_info[:]
    for _ in range(8):
        const, made = {i.name for i in g.initializer}, set()
        for n in g.node:
            if n.op_type in ("Shape", "Constant") or (n.op_type != "If" and n.input and all(i in const or not i for i in n.input)):
                const.update(n.output)
                made.update(n.output)
        live = [n for n in g.node if not set(n.output) <= made]
        need = sorted({i for n in live for i in inputs(n)} & made)
        if need:
            probe = onnx.ModelProto.FromString(m.SerializeToString())
            del probe.graph.output[:]
            probe.graph.output.extend(onnx.ValueInfoProto(name=o) for o in need)
            onnx.save(probe, tmp / "probe.onnx")
            values = session(tmp / "probe.onnx", ort.GraphOptimizationLevel.ORT_DISABLE_ALL).run(None, {"x": x})
            g.initializer.extend(nh.from_array(np.asarray(v), k) for k, v in zip(need, values))
        known, nodes, inlined = {i.name: i for i in g.initializer}, [], 0
        for n in live:
            if n.op_type != "If" or n.input[0] not in known:
                nodes.append(n)
                continue
            inlined += 1
            side = "then_branch" if nh.to_array(known[n.input[0]]).item() else "else_branch"
            branch = next(a.g for a in n.attribute if a.name == side)
            g.initializer.extend(branch.initializer)
            nodes += branch.node
            nodes += [helper.make_node("Identity", [b.name], [o]) for o, b in zip(n.output, branch.output)]
        before = len(g.node)
        replace(g, nodes)
        if len(g.node) == before and not inlined:
            break
    return onnx.shape_inference.infer_shapes(m)


def rewrite(m):
    """Use only operators the NPU runs well: swoosh's log(1 + exp(z)) and Pow are the ones that need help."""
    g = m.graph
    by = {o: n for n in g.node for o in n.output}
    const = {i.name: nh.to_array(i) for i in g.initializer}
    g.initializer.append(nh.from_array(np.array(1, np.float32), "one_f"))
    op = lambda t: by[t].op_type if t in by else None
    alias, nodes = {}, []

    def softplus(z, out):
        # ln(1 + e^z) = max(z, 0) - ln(sigmoid(|z|)); exp would overflow the 16-bit range.
        a = out + "_"
        for kind, i, o in (("Relu", [z], "r"), ("Abs", [z], "a"), ("Sigmoid", [a + "a"], "s"), ("Log", [a + "s"], "l")):
            nodes.append(helper.make_node(kind, i, [a + o], name=a + o))
        nodes.append(helper.make_node("Sub", [a + "r", a + "l"], [out], name=a + "o"))

    def inner(t):
        """z if t = exp(z) + 1"""
        if op(t) != "Add":
            return None
        e = [i for i in by[t].input if op(i) == "Exp"]
        one = [i for i in by[t].input if i in const and const[i].size == 1 and const[i].item() == 1]
        return by[e[0]].input[0] if e and one else None

    for n in g.node:
        i = n.input
        if n.op_type == "Where" and i[0] in const and not const[i[0]].any():
            alias[n.output[0]] = i[2]  # padding mask that masks nothing
        elif n.op_type == "Where" and op(i[2]) == "Cast" and op(by[i[2]].input[0]) == "Log" and (z := inner(by[by[i[2]].input[0]].input[0])):
            softplus(z, n.output[0])
        elif n.op_type == "Add" and {op(k) for k in i} == {"Max", "Log"}:
            z = [k for k in by[next(k for k in i if op(k) == "Max")].input if k not in const]
            assert len(z) == 1, "unexpected log-add-exp"
            softplus(z[0], n.output[0])
        elif n.op_type == "Pow" and i[1] in const and const[i[1]].size == 1 and const[i[1]].item() == 2:
            nodes.append(helper.make_node("Mul", [i[0], i[0]], n.output, name=n.name))
        elif n.op_type == "Pow" and i[1] in const and const[i[1]].size == 1 and const[i[1]].item() == -0.5:
            nodes.append(helper.make_node("Sqrt", [i[0]], [n.output[0] + "_s"], name=n.name + "_s"))
            nodes.append(helper.make_node("Div", ["one_f", n.output[0] + "_s"], n.output, name=n.name))
        elif n.op_type == "Identity" and i[0] not in const:
            alias[n.output[0]] = i[0]
        else:
            nodes.append(n)

    def real(t):
        while t in alias:
            t = alias[t]
        return t

    nodes = copy(nodes)
    for n in nodes:
        for k, t in enumerate(n.input):
            n.input[k] = real(t)
    g.output[0].name = real(g.output[0].name)
    replace(g, nodes)
    del m.metadata_props[:]
    for n in g.node:
        del n.metadata_props[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    return m


class Speech(CalibrationDataReader):
    def __init__(self, files, t):
        self.it = iter(files)
        self.t = t

    def get_next(self):
        f = next(self.it, None)
        if f is None:
            return None
        x = np.fromfile(f, np.float32).reshape(-1, MELS)[: self.t]
        return {"x": np.pad(x, ((0, self.t - len(x)), (0, 0)), constant_values=SILENCE)[None]}


def export(src, calib, out, t):
    assert t > 7 and (t - 7) % 16 == 0, f"{t} frames: (T - 7) must be a multiple of 16"
    x = np.random.default_rng(0).normal(-6, 3, (1, t, MELS)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        m = rewrite(fold(fix_length(src, t, tmp), x, tmp))
        onnx.save(m, tmp / "float.onnx")
        want = session(src).run(["encoder_out"], {"x": x, "x_lens": np.array([t], np.int64)})[0]
        error = np.abs(want - session(tmp / "float.onnx").run(None, {"x": x})[0]).max()
        assert error < 1e-3, f"the rewritten graph differs from the original by {error}"
        ready = tmp / "ready.onnx"
        if not qnn_preprocess_model(tmp / "float.onnx", ready):
            ready = tmp / "float.onnx"
        config = get_qnn_qdq_config(ready, Speech(calib, t), activation_type=QuantType.QUInt16, weight_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax)
        quantize(ready, out / f"encoder_{t}.onnx", config)
    print(f"encoder_{t}.onnx: float graph differs from the original by {error:.1e}")


if __name__ == "__main__":
    src, calib, out, *lengths = sys.argv[1:]
    files = sorted(Path(calib).glob("*.f32"))
    assert files and lengths, __doc__
    Path(out).mkdir(parents=True, exist_ok=True)
    for t in map(int, lengths):
        export(src, files, Path(out), t)
