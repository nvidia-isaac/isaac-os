#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generates a FlatBuffers mirror schema and a ROS 2 converter header from ROS 2 .msg files.

For every requested message (and every message it nests, transitively) this writes into
--out-dir/<stem>/, where <stem> is ros2_<pkg>_<snake_name>:

  <stem>.fbs          the mirror schema, namespace ros2.<pkg>, table <Name>
  <stem>_converter.h  field-by-field conversion functions, and <Name>Converter, the converter to
                      name in from_ros2<> and to_ros2<>

One directory per message because the Holoscan schema macro takes its schema paths relative to the
directory it is called from.

It prints the closure, dependencies first, as one line per message. The tab separated fields are
"<pkg>/msg/<Name>", the file stem, the .msg path and the messages it nests, comma separated and
empty when there are none.

Each .msg is parsed with rosidl_adapter, the parser ROS 2 itself runs on a .msg, so a ROS 2
environment must be sourced. Messages are located by ament layout
(<prefix>/share/<pkg>/msg/<Name>.msg) under --search-path and AMENT_PREFIX_PATH. A message that is
only an .idl, with no .msg, is not found.
"""

import argparse
import dataclasses
import hashlib
import os
from pathlib import Path
import sys
from typing import Any

try:
    from rosidl_adapter import parser as _rosidl  # type: ignore[import-not-found]

    # The rule rosidl uses to name a message's generated header, so the include of a ROS 2 message
    # in a converter always matches the header rosidl_generator_cpp wrote.
    try:
        from rosidl_pycommon import (  # type: ignore[import-not-found]
            convert_camel_case_to_lower_case_underscore as camel_to_snake,
        )
    except ImportError:  # ROS 2 Humble has the same function in rosidl_cmake
        from rosidl_cmake import (  # type: ignore[import-not-found]
            convert_camel_case_to_lower_case_underscore as camel_to_snake,
        )
except ImportError:  # reported by parse_message, which says what to do
    _rosidl = None

# ROS primitive -> FlatBuffers type.
_PRIMITIVES = {
    'bool': 'bool',
    'byte': 'ubyte',
    'char': 'ubyte',
    'float32': 'float',
    'float64': 'double',
    'int8': 'byte',
    'uint8': 'ubyte',
    'int16': 'short',
    'uint16': 'ushort',
    'int32': 'int',
    'uint32': 'uint',
    'int64': 'long',
    'uint64': 'ulong',
    'string': 'string',
}


class CodegenError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class MessageRef:
    """A message named by package and type, with the names derived from it."""

    package: str
    name: str

    @property
    def full(self) -> str:
        return f'{self.package}/msg/{self.name}'

    @property
    def snake(self) -> str:
        return camel_to_snake(self.name)

    @property
    def stem(self) -> str:
        return f'ros2_{self.package}_{self.snake}'

    @property
    def cpp_ros2(self) -> str:
        return f'::{self.package}::msg::{self.name}'

    @property
    def cpp_hsdk(self) -> str:
        return f'::ros2::{self.package}::{self.name}T'


@dataclasses.dataclass(frozen=True)
class Field:
    name: str
    kind: Any  # the rosidl_adapter Type of the field: its array and string bounds are read from it
    msg: MessageRef | None  # the message the field holds, or None for a primitive or a string


@dataclasses.dataclass
class Message:
    ref: MessageRef
    fields: list
    nested: list  # MessageRefs this message's fields reference, in first-use order
    source: str  # the .msg file this was parsed from


def _field(source, ref: MessageRef) -> Field:
    kind = source.type
    if kind.type in ('time', 'duration'):
        raise CodegenError(
            f"{ref.full}: field '{source.name}': ROS 2 has no {kind.type} field type; "
            f'use builtin_interfaces/{kind.type.capitalize()}'
        )
    if kind.type == 'wstring':
        raise CodegenError(
            f"{ref.full}: field '{source.name}': wstring fields are not supported "
            '(no lossless FlatBuffers mapping)'
        )
    msg = None if kind.is_primitive_type() else MessageRef(kind.pkg_name, kind.type)
    return Field(source.name, kind, msg)


def parse_message(path: Path, ref: MessageRef) -> Message:
    """Reads the fields of a .msg; its constants and default values are not mirrored."""
    if _rosidl is None:
        raise CodegenError(
            'the rosidl Python packages were not found; source a ROS 2 environment first'
        )
    try:
        spec = _rosidl.parse_message_file(ref.package, str(path))
    except Exception as error:  # pylint: disable=broad-exception-caught
        # rosidl_adapter raises several exception types of its own.
        raise CodegenError(f'{ref.full}: {error}') from error
    fields = [_field(source, ref) for source in spec.fields]
    nested = list(dict.fromkeys(field.msg for field in fields if field.msg))
    return Message(ref, fields, nested, str(path))


def parse_ref(full: str) -> MessageRef:
    parts = full.split('/')
    if len(parts) == 3 and parts[1] == 'msg':
        return MessageRef(parts[0], parts[2])
    raise CodegenError(f"expected <pkg>/msg/<Name>, got '{full}'")


def _prefixes(search_path):
    prefixes = list(search_path)
    return prefixes + [p for p in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep) if p]


def _generates_buffers(prefixes) -> bool:
    """Whether this ROS install maps an unbounded uint8[] to rosidl::Buffer.

    rosidl_generator_cpp does that on every release that ships rosidl_buffer, and on no other.
    """
    return any((Path(prefix) / 'share' / 'rosidl_buffer').is_dir() for prefix in prefixes)


def _reject_buffer_fields(message: Message, stack) -> None:
    for field in message.fields:
        # rosidl_adapter writes a char as a uint8 in the .idl: an unbounded char[] is a Buffer too.
        kind = field.kind
        if kind.type in ('uint8', 'char') and kind.is_dynamic_array() and not kind.is_upper_bound:
            path = ' -> '.join(ref.full for ref in [*stack, message.ref])
            raise CodegenError(
                f'{message.ref.full}.{field.name} is an unbounded {kind.type}[], which this ROS '
                'install '
                'generates as rosidl::Buffer (its data can live in GPU memory), and buffer fields '
                'are not supported. Write a TensorConverter by hand for a message that carries '
                'one' + (f' (reached through {path})' if stack else '')
            )


def _find_message(ref: MessageRef, prefixes) -> Path:
    for prefix in prefixes:
        candidate = Path(prefix) / 'share' / ref.package / 'msg' / f'{ref.name}.msg'
        if candidate.is_file():
            return candidate
    raise CodegenError(
        f'cannot find {ref.full}.msg; searched share/{ref.package}/msg under: '
        + (', '.join(prefixes) or '(no prefixes)')
    )


def load_closure(roots, search_path):
    """Parses roots and everything they nest. Returns messages, dependencies first."""
    prefixes = _prefixes(search_path)
    reject_buffers = _generates_buffers(prefixes)
    loaded = {}
    order = []

    def visit(ref, stack):
        if ref in loaded:
            return
        path = _find_message(ref, prefixes)
        message = parse_message(path, ref)
        if reject_buffers:
            _reject_buffer_fields(message, stack)
        for dep in message.nested:
            visit(dep, stack + [ref])
        loaded[ref] = message
        order.append(message)

    for ref in roots:
        visit(ref, [])
    return order


def file_identifier(ref: MessageRef) -> str:
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    digest = hashlib.sha256(ref.full.encode()).digest()
    return ''.join(alphabet[b % len(alphabet)] for b in digest[:4])


def _fbs_type(field: Field) -> str:
    if field.msg is None:
        element = _PRIMITIVES[field.kind.type]
    else:
        element = f'ros2.{field.msg.package}.{field.msg.name}'
    return f'[{element}]' if field.kind.is_array else element


def generate_fbs(message: Message) -> str:
    lines = [
        '// Generated by ros2_msg_codegen.py from ' + message.ref.full + '. Do not edit.',
        '',
    ]
    for dep in message.nested:
        lines.append(f'include "{dep.stem}.fbs";')
    if message.nested:
        lines.append('')
    lines.append(f'namespace ros2.{message.ref.package};')
    lines.append('')
    lines.append(f'table {message.ref.name} {{')
    for field_id, field in enumerate(message.fields):
        lines.append(f'  {field.name}: {_fbs_type(field)} (id: {field_id});')
    lines.append('}')
    lines.append('')
    lines.append(f'root_type {message.ref.name};')
    lines.append(f'file_identifier "{file_identifier(message.ref)}";')
    return '\n'.join(lines) + '\n'


def _to_hsdk_stmt(field: Field) -> list:
    n = field.name
    if not field.kind.is_array:
        if field.msg is None:
            return [f'out.{n} = in.{n};']
        return [
            f'out.{n} = std::make_shared<{field.msg.cpp_hsdk}>();',
            f'mirror_to_hsdk(in.{n}, *out.{n});',
        ]
    if field.msg is None:
        return [f'out.{n}.assign(in.{n}.begin(), in.{n}.end());']
    hsdk = field.msg.cpp_hsdk
    return [
        f'out.{n}.clear();',
        f'out.{n}.reserve(in.{n}.size());',
        f'for (const auto& element : in.{n}) {{',
        f'  auto converted = std::make_shared<{hsdk}>();',
        '  mirror_to_hsdk(element, *converted);',
        f'  out.{n}.push_back(std::move(converted));',
        '}',
    ]


def _bound_checks(field: Field) -> list:
    """Checks a vector or string against the bound the ROS 2 type enforces by throwing."""
    n = field.name
    kind = field.kind
    lines = []
    if kind.is_upper_bound:
        lines += [
            f'if (in.{n}.size() > {kind.array_size}U) {{',
            f'  return fmt::format("{{}}: {{}} elements exceed its bound of {{}}", "{n}", '
            f'in.{n}.size(), {kind.array_size});',
            '}',
        ]
    if kind.string_upper_bound and kind.is_array:
        lines += [
            f'for (const auto& element : in.{n}) {{',
            f'  if (element.size() > {kind.string_upper_bound}U) {{',
            '    return fmt::format('
            f'"{{}}: a string of {{}} characters exceeds its bound of {{}}", '
            f'"{n}", element.size(), {kind.string_upper_bound});',
            '  }',
            '}',
        ]
    elif kind.string_upper_bound:
        lines += [
            f'if (in.{n}.size() > {kind.string_upper_bound}U) {{',
            f'  return fmt::format("{{}}: {{}} characters exceed its bound of {{}}", "{n}", '
            f'in.{n}.size(), {kind.string_upper_bound});',
            '}',
        ]
    return lines


def _to_ros2_stmt(field: Field) -> list:
    n = field.name
    if not field.kind.is_array:
        if field.msg is None:
            return [*_bound_checks(field), f'out.{n} = in.{n};']
        return [
            f'if (in.{n}) {{',
            f'  if (auto error = mirror_to_ros2(*in.{n}, out.{n}); !error.empty()) {{',
            '    return error;',
            '  }',
            '}',
        ]
    lines = _bound_checks(field)
    fixed = field.kind.is_fixed_size_array()
    if fixed:
        lines += [
            f'if (!in.{n}.empty() && in.{n}.size() != out.{n}.size()) {{',
            f'  return fmt::format("{{}}: expected {{}} elements, got {{}}", "{n}", '
            f'out.{n}.size(), in.{n}.size());',
            '}',
        ]
    if field.msg is None:
        if fixed:
            lines.append(f'std::copy(in.{n}.begin(), in.{n}.end(), out.{n}.begin());')
        else:
            lines.append(f'out.{n}.assign(in.{n}.begin(), in.{n}.end());')
        return lines
    if not fixed:
        lines.append(f'out.{n}.resize(in.{n}.size());')
    lines += [
        f'for (std::size_t i = 0; i < in.{n}.size(); ++i) {{',
        f'  if (!in.{n}[i]) {{',
        '    continue;',
        '  }',
        f'  if (auto error = mirror_to_ros2(*in.{n}[i], out.{n}[i]); !error.empty()) {{',
        '    return error;',
        '  }',
        '}',
    ]
    return lines


def _indent(lines, spaces):
    pad = ' ' * spaces
    return [pad + line if line else line for line in lines]


def generate_converter(message: Message) -> str:
    ref = message.ref
    to_hsdk_body = []
    to_ros2_body = []
    for field in message.fields:
        to_hsdk_body += _to_hsdk_stmt(field)
        to_ros2_body += _to_ros2_stmt(field)

    includes = [
        '#include <algorithm>',
        '#include <cstddef>',
        '#include <memory>',
        '#include <string>',
        '#include <utility>',
        '',
        '#include <fmt/format.h>',
        '',
        f'#include <{ref.package}/msg/{ref.snake}.hpp>',
        '',
        '#include <holoscan/robotics/ros2/mirror_converter.h>',
        f'#include "{ref.stem}_generated.h"',
        f'#include "{ref.stem}_schema_traits.h"',
    ]
    includes += [f'#include "{dep.stem}_converter.h"' for dep in message.nested]

    out = [
        '// Generated by ros2_msg_codegen.py from ' + ref.full + '. Do not edit.',
        '',
        '#pragma once',
        '',
        *includes,
        '',
        f'namespace ros2::{ref.package} {{',
        '',
        '// Both directions return an empty string on success, or why the conversion failed.',
        f'[[nodiscard]] inline std::string mirror_to_ros2([[maybe_unused]] const {ref.name}T& in,',
        f'                                                [[maybe_unused]] {ref.cpp_ros2}& out) {{',
        *_indent(to_ros2_body, 2),
        '  return {};',
        '}',
        '',
        f'inline void mirror_to_hsdk([[maybe_unused]] const {ref.cpp_ros2}& in,',
        f'                           [[maybe_unused]] {ref.name}T& out) {{',
        *_indent(to_hsdk_body, 2),
        '}',
        '',
        '// The converter to name in from_ros2<> and to_ros2<>.',
        f'using {ref.name}Converter =',
        f'    holoscan::robotics::ros2::MirrorConverter<{ref.cpp_ros2}, {ref.cpp_hsdk}>;',
        '',
        f'}}  // namespace ros2::{ref.package}',
    ]
    return '\n'.join(out) + '\n'


def _write_if_changed(path: Path, content: str) -> None:
    if path.is_file() and path.read_text() == content:
        return
    path.write_text(content)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--msg', action='append', required=True, help='<pkg>/msg/<Name>')
    parser.add_argument('--search-path', action='append', default=[])
    args = parser.parse_args(argv)

    try:
        messages = load_closure([parse_ref(m) for m in args.msg], args.search_path)
    except CodegenError as error:
        print(f'ros2_msg_codegen: {error}', file=sys.stderr)
        return 1

    for message in messages:
        message_dir = args.out_dir / message.ref.stem
        message_dir.mkdir(parents=True, exist_ok=True)
        _write_if_changed(message_dir / f'{message.ref.stem}.fbs', generate_fbs(message))
        _write_if_changed(
            message_dir / f'{message.ref.stem}_converter.h', generate_converter(message)
        )
    for message in messages:
        nested = ','.join(dep.full for dep in message.nested)
        print(f'{message.ref.full}\t{message.ref.stem}\t{message.source}\t{nested}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
