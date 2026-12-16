#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

_CODEGEN = Path(__file__).resolve().parent.parent / 'tools' / 'ros2_msg_codegen.py'
_spec = importlib.util.spec_from_file_location('ros2_msg_codegen', _CODEGEN)
assert _spec is not None and _spec.loader is not None
codegen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(codegen)

MESSAGES = {
    'builtin_interfaces/msg/Time.msg': 'int32 sec\nuint32 nanosec\n',
    'std_msgs/msg/Header.msg': '# metadata\nbuiltin_interfaces/Time stamp\nstring frame_id\n',
    'geometry_msgs/msg/Point.msg': 'float64 x\nfloat64 y\nfloat64 z\n',
    'test_msgs/msg/Everything.msg': (
        'uint8 STATE_OK=0\n'
        'string GREETING = "hi # not a comment"\n'
        'std_msgs/Header header\n'
        'bool flag\n'
        'byte raw\n'
        'int16 small\n'
        'float32 ratio 0.5\n'
        'string<=8 label\n'
        'float32[] samples\n'
        'float64[3] fixed\n'
        'uint8[<=16] bounded\n'
        'string[] names\n'
        'geometry_msgs/Point origin\n'
        'geometry_msgs/Point[] path\n'
        'Inner inner\n'
    ),
    'test_msgs/msg/Inner.msg': 'int32 value\n',
    'test_msgs/msg/Blob.msg': 'string label\nuint8[] data\n',
    'test_msgs/msg/HoldsBlob.msg': 'string name\nBlob blob\n',
    'test_msgs/msg/CharBlob.msg': 'char[] text\n',
    'test_msgs/msg/NotBuffers.msg': (
        'uint8[<=4] bounded\nuint8[4] fixed\nbyte[] raw\nint8[] signed\n'
    ),
    'test_msgs/msg/Empty.msg': '# no fields\n',
    'test_msgs/msg/LowercaseConstant.msg': 'uint8 foo=1\n',
    'test_msgs/msg/Defaults.msg': (
        'uint8 OK=0\nstring URL="a=b" # = in a comment\nfloat32 x 0.5\n'
    ),
    'test_msgs/msg/Bounded.msg': (
        'int32[<=3] xs\nstring<=4 name\nstring<=2[] tags\nInner[<=1] inners\n'
    ),
    'test_msgs/msg/BoundOnInt.msg': 'int32<=5 x\n',
    'test_msgs/msg/TwiceField.msg': 'int32 a\nstring a\n',
    'test_msgs/msg/WideString.msg': 'wstring text\n',
    'test_msgs/msg/Timed.msg': 'time stamp\n',
    # Words FlatBuffers uses as keywords are fine as field names.
    'test_msgs/msg/KeywordFields.msg': 'int32 table\nint32 include\nint32 root_type\n',
}


class CodegenTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / 'prefix'
        for relative, text in MESSAGES.items():
            package, _, rest = relative.partition('/')
            path = self.root / 'share' / package / rest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def closure(self, *roots):
        return codegen.load_closure([codegen.parse_ref(r) for r in roots], [str(self.root)])

    def test_closure_lists_dependencies_before_dependents(self):
        names = [m.ref.full for m in self.closure('test_msgs/msg/Everything')]
        self.assertEqual(
            names,
            [
                'builtin_interfaces/msg/Time',
                'std_msgs/msg/Header',
                'geometry_msgs/msg/Point',
                'test_msgs/msg/Inner',
                'test_msgs/msg/Everything',
            ],
        )

    def test_fbs_maps_every_field_kind_in_declaration_order(self):
        message = self.closure('test_msgs/msg/Everything')[-1]
        fbs = codegen.generate_fbs(message)
        for line in [
            'include "ros2_std_msgs_header.fbs";',
            'namespace ros2.test_msgs;',
            'header: ros2.std_msgs.Header (id: 0);',
            'flag: bool (id: 1);',
            'raw: ubyte (id: 2);',
            'small: short (id: 3);',
            'ratio: float (id: 4);',
            'label: string (id: 5);',
            'samples: [float] (id: 6);',
            'fixed: [double] (id: 7);',
            'bounded: [ubyte] (id: 8);',
            'names: [string] (id: 9);',
            'origin: ros2.geometry_msgs.Point (id: 10);',
            'path: [ros2.geometry_msgs.Point] (id: 11);',
            'inner: ros2.test_msgs.Inner (id: 12);',
            'root_type Everything;',
        ]:
            self.assertIn(line, fbs)
        # Constants are not fields, and ROS 2 generates them on the message type.
        self.assertNotIn('STATE_OK', fbs)
        self.assertNotIn('GREETING', fbs)
        self.assertNotIn('STATE_OK', codegen.generate_converter(message))

    def _closure_without_environment(self, *roots, buffers):
        if buffers:
            (self.root / 'share' / 'rosidl_buffer').mkdir(parents=True, exist_ok=True)
        with mock.patch.dict(os.environ, {'AMENT_PREFIX_PATH': '', 'CMAKE_PREFIX_PATH': ''}):
            return self.closure(*roots)

    def test_rejects_a_buffer_field_when_the_install_generates_buffers(self):
        with self.assertRaisesRegex(codegen.CodegenError, r'Blob\.data is an unbounded uint8'):
            self._closure_without_environment('test_msgs/msg/Blob', buffers=True)

    def test_rejects_an_unbounded_char_array_as_a_buffer_too(self):
        # rosidl_generator_cpp makes a rosidl::Buffer of it, as of a uint8[].
        with self.assertRaisesRegex(codegen.CodegenError, r'CharBlob\.text is an unbounded char'):
            self._closure_without_environment('test_msgs/msg/CharBlob', buffers=True)

    def test_names_the_path_to_a_nested_buffer_field(self):
        with self.assertRaisesRegex(
            codegen.CodegenError, r'reached through test_msgs/msg/HoldsBlob -> test_msgs/msg/Blob'
        ):
            self._closure_without_environment('test_msgs/msg/HoldsBlob', buffers=True)

    def test_accepts_buffer_shaped_fields_without_rosidl_buffer(self):
        names = [
            m.ref.name
            for m in self._closure_without_environment('test_msgs/msg/HoldsBlob', buffers=False)
        ]
        self.assertEqual(names, ['Blob', 'HoldsBlob'])
        self._closure_without_environment('test_msgs/msg/CharBlob', buffers=False)

    def test_accepts_arrays_that_are_not_buffers(self):
        self._closure_without_environment('test_msgs/msg/NotBuffers', buffers=True)

    def test_file_identifier_is_four_stable_characters(self):
        ref = codegen.parse_ref('test_msgs/msg/Inner')
        identifier = codegen.file_identifier(ref)
        self.assertEqual(len(identifier), 4)
        self.assertEqual(identifier, codegen.file_identifier(ref))
        self.assertNotEqual(
            identifier, codegen.file_identifier(codegen.parse_ref('test_msgs/msg/Empty'))
        )

    def test_converter_is_named_next_to_the_mirror_type(self):
        header = codegen.generate_converter(self.closure('test_msgs/msg/Inner')[-1])
        self.assertIn('#include <holoscan/robotics/ros2/mirror_converter.h>', header)
        self.assertIn('namespace ros2::test_msgs {', header)
        self.assertIn('using InnerConverter =', header)
        self.assertIn(
            'holoscan::robotics::ros2::MirrorConverter<'
            '::test_msgs::msg::Inner, ::ros2::test_msgs::InnerT>;',
            header,
        )
        # Nothing is specialized: the bridge is handed the type by name.
        self.assertNotIn('template <>', header)
        self.assertNotIn('namespace isaac::os::ros2_bridge', header)

    def test_both_conversion_functions_leave_unused_parameters_unnamed_in_use(self):
        # An empty message uses neither parameter in either function.
        header = codegen.generate_converter(self.closure('test_msgs/msg/Empty')[-1])
        self.assertIn('mirror_to_ros2([[maybe_unused]] const EmptyT& in,', header)
        self.assertIn('[[maybe_unused]] ::test_msgs::msg::Empty& out) {', header)
        self.assertIn('mirror_to_hsdk([[maybe_unused]] const ::test_msgs::msg::Empty& in,', header)
        self.assertIn('[[maybe_unused]] EmptyT& out) {', header)

    def test_string_bounds_are_checked(self):
        # The C++ tests cover the bounds of vectors; no message there has a bounded string.
        header = codegen.generate_converter(self.closure('test_msgs/msg/Bounded')[-1])
        self.assertIn('if (in.name.size() > 4U) {', header)
        self.assertIn('if (element.size() > 2U) {', header)

    def test_a_message_rosidl_adapter_rejects_is_reported_with_its_name(self):
        for name in ('BoundOnInt', 'TwiceField', 'LowercaseConstant'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(codegen.CodegenError, f'test_msgs/msg/{name}: '):
                    self.closure(f'test_msgs/msg/{name}')

    def test_constants_are_skipped_and_a_default_does_not_hide_its_field(self):
        message = self.closure('test_msgs/msg/Defaults')[-1]
        self.assertEqual([f.name for f in message.fields], ['x'])

    def test_a_field_named_like_a_flatbuffers_keyword_is_accepted(self):
        message = self.closure('test_msgs/msg/KeywordFields')[-1]
        self.assertEqual([f.name for f in message.fields], ['table', 'include', 'root_type'])
        self.assertIn('table: int (id: 0);', codegen.generate_fbs(message))

    def test_rejects_unsupported_input(self):
        with self.assertRaisesRegex(codegen.CodegenError, 'wstring'):
            self.closure('test_msgs/msg/WideString')
        with self.assertRaisesRegex(codegen.CodegenError, 'no time field type'):
            self.closure('test_msgs/msg/Timed')
        with self.assertRaisesRegex(codegen.CodegenError, 'cannot find'):
            self.closure('test_msgs/msg/Missing')

    def test_main_writes_files_and_prints_the_closure(self):
        out_dir = Path(self._tmp.name) / 'out'
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = codegen.main(
                [
                    '--out-dir',
                    str(out_dir),
                    '--search-path',
                    str(self.root),
                    '--msg',
                    'test_msgs/msg/Inner',
                ]
            )
        self.assertEqual(rc, 0)
        # One tab separated line per message: its name, its file stem, the .msg it came from,
        # which CMake watches for changes, and the messages it nests.
        name, stem, source, nested = output.getvalue().splitlines()[0].split('\t')
        self.assertEqual((name, stem), ('test_msgs/msg/Inner', 'ros2_test_msgs_inner'))
        self.assertEqual(nested, '')
        self.assertEqual(Path(source), self.root / 'share' / 'test_msgs' / 'msg' / 'Inner.msg')
        self.assertTrue((out_dir / 'ros2_test_msgs_inner' / 'ros2_test_msgs_inner.fbs').is_file())
        self.assertTrue(
            (out_dir / 'ros2_test_msgs_inner' / 'ros2_test_msgs_inner_converter.h').is_file()
        )

    def test_main_prints_the_messages_each_message_nests(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            codegen.main(
                [
                    '--out-dir',
                    str(Path(self._tmp.name) / 'out'),
                    '--search-path',
                    str(self.root),
                    '--msg',
                    'test_msgs/msg/Everything',
                ]
            )
        nested = {
            line.split('\t')[0]: line.split('\t')[3] for line in output.getvalue().splitlines()
        }
        self.assertEqual(nested['test_msgs/msg/Inner'], '')
        self.assertEqual(
            nested['test_msgs/msg/Everything'],
            'std_msgs/msg/Header,geometry_msgs/msg/Point,test_msgs/msg/Inner',
        )

    def test_rewriting_unchanged_output_keeps_the_file_untouched(self):
        out_dir = Path(self._tmp.name) / 'out'
        args = [
            '--out-dir',
            str(out_dir),
            '--search-path',
            str(self.root),
            '--msg',
            'test_msgs/msg/Inner',
        ]
        codegen.main(args)
        target = out_dir / 'ros2_test_msgs_inner' / 'ros2_test_msgs_inner.fbs'
        # Age the file, so a rewrite would show whatever the timestamp granularity.
        aged = target.stat().st_mtime_ns - 10_000_000_000
        os.utime(target, ns=(aged, aged))
        codegen.main(args)
        self.assertEqual(target.stat().st_mtime_ns, aged)


if __name__ == '__main__':
    unittest.main()
