# Pre-Commit scripts

## Directory Check

A small tool to check that directories are named consistently.

The tool checks that a directory is not using a forbidden name. This could
easily be extended to also allow regex patterns.

The tool can be configured by modifying the `FORBIDDEN_DIRS` variable directly
in the script.

## License Check

The `license_check.py` tool ensures that all source files in the repository contain the
appropriate license header. This helps maintain compliance with open source licensing
requirements.

- The script scans files in the repository and checks for the presence of a required
  license header at the top of each file.
- The set of file types and the expected license header are defined within the script.
- If a file is missing the required header, the script adds one.
- A header needs the NVIDIA `SPDX-FileCopyrightText` line, with `All rights reserved.` on
  the same line, and `SPDX-License-Identifier: Apache-2.0`, which is what the script adds.
  The script removes the Apache-2.0 notice paragraph from headers whose only copyright
  holder is NVIDIA.
- Files whose type is neither supported nor exempt fail the check. To fix this, add the
  comment style to `FILE_TYPE_CONFIG`, or exempt the file in `EXEMPT_SUFFIXES`,
  `EXEMPT_NAMES` or `EXEMPT_PATH_PATTERNS`. Extensionless dotfiles such as `.gitignore`
  are exempt.

## Robotics Metadata Check

The `check-robotics-metadata` hook checks the Robotics module descriptor and its example
application descriptors against the schemas shipped in `holoscan-cli==5.1.0`. It uses the
upstream validator and its local schema files. It does not copy schemas or run commands from
metadata. The `test-robotics-metadata` hook checks failure cases against the same validator.

Both hooks run through `tools/lint/run_lint.sh --all-files`, including the existing CI lint job.
Their isolated Python environments require Python 3.11 or newer. The hooks install their pinned
dependencies automatically; no host package installation is needed. Update their CLI pin together
with the repository's `pyproject.toml` pin. The check rejects a version mismatch.

To run only these checks:

```sh
pre-commit run check-robotics-metadata --all-files
pre-commit run test-robotics-metadata --all-files
```

The check requires the module and pose-tree example descriptors. It also checks metadata in
additional Robotics examples. Missing files, invalid JSON, wrong descriptor envelopes, and schema
violations return a failing exit status. Other application metadata remains outside this check.
