# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a model whose actions identify each camera and the joint state."""

from pathlib import Path

import onnx
from onnx import TensorProto
from onnx import helper

cameras = ['ego', 'wrist', 'other']
inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2, 2, 3]) for name in cameras]
inputs.append(helper.make_tensor_value_info('state', TensorProto.FLOAT, [2]))
nodes = [
    helper.make_node('ReduceMean', [name], [name + '_mean'], axes=[1, 2, 3], keepdims=0)
    for name in cameras
]
nodes += [
    helper.make_node('ReduceSum', ['state'], ['state_sum'], keepdims=1),
    helper.make_node(
        'Concat', ['ego_mean', 'wrist_mean', 'other_mean', 'state_sum'], ['markers'], axis=0
    ),
    helper.make_node('Reshape', ['markers', 'shape'], ['actions']),
]
shape = helper.make_tensor('shape', TensorProto.INT64, [3], [1, 2, 2])
graph = helper.make_graph(
    nodes,
    'camera_markers',
    inputs,
    [helper.make_tensor_value_info('actions', TensorProto.FLOAT, [1, 2, 2])],
    [shape],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name('three_camera.onnx'))
