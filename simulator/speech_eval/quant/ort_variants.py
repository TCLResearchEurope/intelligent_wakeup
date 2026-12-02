#!/usr/bin/env python3
"""Make load-time variants of an ONNX model (mlq, phase 2). Runs in /srv/llm/envs/mlq-quant (onnx + onnxruntime 1.32).

  extdata  IN.onnx OUT.onnx [--align 65536] [--min 1024]
           move every initializer >= --min bytes into OUT.onnx.data at --align-aligned offsets, so ORT can mmap
           the weights instead of reading them into the heap (file-backed pages are shared and reclaimable)
  optimize IN.onnx OUT.onnx [--level basic|extended|all] [--threads N]
           save ORT's graph-optimised model (session.optimized_model_filepath) so a later load can skip the
           optimisation passes (load it with graph_optimization_level=ORT_DISABLE_ALL)
  q4       IN.onnx OUT.onnx [--block 32] [--sym]
           int4 weight-only quantisation of MatMul weights (MatMulNBits, ORT MatMulNBitsQuantizer)
  int8     IN.onnx OUT.onnx [--ops MatMul,Conv]  dynamic int8 (quantize_dynamic, QInt8 weights); on a q4 model use
           --ops Conv to also int8 the convolutions (q4 MatMul + int8 Conv)
"""
from __future__ import annotations

import argparse
import os

import onnx
from onnx import numpy_helper  # noqa: F401


def extdata(a) -> None:
    m = onnx.load(a.inp, load_external_data=True)
    data_name = os.path.basename(a.out) + ".data"
    path = os.path.join(os.path.dirname(os.path.abspath(a.out)), data_name)
    off = 0
    n = 0
    with open(path, "wb") as f:
        for t in m.graph.initializer:
            if not t.HasField("raw_data"):
                # convert typed fields to raw
                arr = onnx.numpy_helper.to_array(t)
                t.CopyFrom(onnx.numpy_helper.from_array(arr, t.name))
            if len(t.raw_data) < a.min:
                continue
            pad = (-off) % a.align
            f.write(b"\0" * pad)
            off += pad
            f.write(t.raw_data)
            del t.external_data[:]
            for k, v in (("location", data_name), ("offset", str(off)), ("length", str(len(t.raw_data)))):
                e = t.external_data.add()
                e.key, e.value = k, v
            t.data_location = onnx.TensorProto.EXTERNAL
            off += len(t.raw_data)
            t.ClearField("raw_data")
            n += 1
    onnx.save(m, a.out)
    print(f"{a.out}: {n} tensors -> {path} ({off / 2**20:.1f} MiB, align {a.align})")


def optimize(a) -> None:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = {"basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                   "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                                   "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[a.level]
    so.optimized_model_filepath = a.out
    so.intra_op_num_threads = a.threads
    if a.ext:
        so.add_session_config_entry("session.optimized_model_external_initializers_file_name", os.path.basename(a.out) + ".data")
        so.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    ort.InferenceSession(a.inp, so, providers=["CPUExecutionProvider"])
    print(f"{a.out} written ({a.level})")


def q4(a) -> None:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(a.inp, load_external_data=True)
    q = MatMulNBitsQuantizer(m, block_size=a.block, is_symmetric=a.sym, accuracy_level=a.acc)
    q.process()
    big = q.model.model.ByteSize() > 1.8e9
    q.model.save_model_to_file(a.out, use_external_data_format=big)
    print(f"{a.out} written (q4 block {a.block}, sym={a.sym}, accuracy_level={a.acc})")


def int8(a) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    ops = a.ops.split(",")
    excl = []
    if a.exclude:
        import re
        m = onnx.load(a.inp, load_external_data=False)
        excl = [n.name for n in m.graph.node if re.search(a.exclude, n.name)]
        print(f"excluding {len(excl)} nodes matching {a.exclude}")
    quantize_dynamic(a.inp, a.out, op_types_to_quantize=ops, weight_type=QuantType.QInt8, per_channel=a.per_channel,
                     nodes_to_exclude=excl,
                     use_external_data_format=a.ext)
    print(f"{a.out} written (dynamic int8, {ops}, per_channel={a.per_channel})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extdata", "optimize", "q4", "int8"])
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--align", type=int, default=65536)
    ap.add_argument("--min", type=int, default=1024)
    ap.add_argument("--level", default="extended")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ext", action="store_true", help="optimize: write initializers as external data")
    ap.add_argument("--ops", default="MatMul,Conv")
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--exclude", default="", help="int8: regex of node names to keep in float")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--acc", type=int, default=4, help="MatMulNBits accuracy_level (4 = int8 compute on CPU)")
    a = ap.parse_args()
    {"extdata": extdata, "optimize": optimize, "q4": q4, "int8": int8}[a.cmd](a)


if __name__ == "__main__":
    main()
