"""Exports the nearest-patch search as a tiny ONNX graph, which is much faster in the browser than plain JavaScript.

    uv run python src/export_match.py --out web/public/model/match.onnx
"""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def match_model():
    """Cosine similarity of each test patch [P, D] to its closest reference patch [R, D], both L2-normalized."""
    nodes = [
        helper.make_node("Transpose", ["reference"], ["transposed"], perm=[1, 0]),
        helper.make_node("MatMul", ["test", "transposed"], ["similarities"]),
        helper.make_node("ReduceMax", ["similarities"], ["closest"], axes=[1], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "match",
        [
            helper.make_tensor_value_info("test", TensorProto.FLOAT, ["P", "D"]),
            helper.make_tensor_value_info("reference", TensorProto.FLOAT, ["R", "D"]),
        ],
        [helper.make_tensor_value_info("closest", TensorProto.FLOAT, ["P"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    onnx.save(match_model(), ap.parse_args().out)
