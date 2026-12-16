<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Wuji Hand 2 selection

The operators share one session for a left and a right Wuji Hand 2.
Empty or omitted serial numbers enable automatic discovery:

```yaml
wuji_hands:
  left_serial_number: ''
  right_serial_number: ''
  state_timeout: 1.0 # seconds
  effort_limit: 1.5 # amperes
```

The SDK scans USB and UDP devices. Scan results do not include handedness, so the
adapter briefly connects to each discovered Wuji Hand 2 to query its side. These
queries do not enable motors. Duplicate serials reported by both transports count
as one device.

Discovery requires exactly one candidate for each unspecified side. Missing hands,
multiple candidates, or a failed handedness query stop startup. Diagnostics list
ambiguous serials. Set one or both serial numbers explicitly to select a particular
pair when multiple hands are connected. Explicit selections still check the model,
handedness, and joint availability; supplying both serials skips discovery.
In shared environments, set both serial numbers explicitly to select the intended
hands, since discovery includes UDP devices on the network.

After both selected hands report complete state, the session logs their serials.
Motor enable remains a separate request: it requires positive gains and an initial
command close to the measured pose.

## SDK archive selection

The SDK version is fixed at 2026.8.17. The default archive URL and SHA256 select
that release for the target architecture. `ISAAC_WUJI_SDK_VERSION` is not a
configuration override.

Use `ISAAC_WUJI_SDK_URL` to select a mirror and `ISAAC_WUJI_SDK_SHA256` to supply
its archive hash. Both accept CMake cache values or same-named environment variables;
existing cache values take precedence. Nonempty overrides remain unchanged on
reconfigure. Clear them with `-DISAAC_WUJI_SDK_URL=` and
`-DISAAC_WUJI_SDK_SHA256=` to restore the pinned defaults, including in older build
caches that saved generated defaults as overrides.

## Units at the graph boundary

The [vendor control guide](https://docs.wuji.tech/docs/en/wuji-hand/latest/control-guide)
defines both feedback and feedforward `effort` as motor current in amperes.
`HandJoints.effort` follows that native SDK contract. The session exposes feedback
as `HandsState.current`, also in amperes. Position is in radians and velocity in rad/s.

The shared [JointStateCpu schema](../../modules/robotics/schemas/joint/joint_state_cpu.fbs)
defines optional effort as joint torque (N.m) or force (N). The subscriber therefore
leaves that vector empty: joint torque is unavailable, not zero. It never publishes
motor current in a torque-valued field. Native current remains available through
the session API. Consumers that join body and hand states must preserve unavailable
effort rather than interpreting it as measured zero torque.

Set command feedforward effort to zero. Nonzero joint torque is rejected because
this integration has no calibrated conversion to motor current. A rejected command
faults the session and attempts motor disable. Zero feedforward becomes zero native
current; position control remains available. Gains retain the native Wuji units:
`kp` in A/rad and `kd` in A.s/rad. `effort_limit` is a motor-current limit in amperes,
not a joint-torque limit.

## Timeout and cleanup

`state_timeout` is a finite duration in **seconds**, defaulting to **1.0 s**. It must
be at least **0.001 s** (1 ms) and fit within the system steady clock's duration
range. The session stores whole milliseconds; fractional milliseconds are truncated.
It controls two existing checks:

- After both SDK connections open, initial waiting allows up to this duration for
  both hands to report fresh, complete state. It does not bound scanning or the
  vendor's connection and query calls.
- During operation, each hand's last accepted complete frame must be no older than
  this duration. Age uses the local steady-clock arrival time, not the device clock.

A complete frame contains all 20 joints exactly once with finite values. Invalid
or incomplete frames are discarded without refreshing the accepted-frame timestamp.
A hand that keeps sending invalid frames therefore still reaches the freshness timeout.
The same duration remains in use for initial waiting and runtime freshness; separate
timeouts or a tighter value need a separate design and hardware-validation decision.

`command_timeout` is a separate finite duration in seconds, defaulting to **1.0 s**.
It must be at least 1 ms and fit the supported duration range; fractional milliseconds
round up. The first successful two-hand hold-and-enable batch arms it. Later successful
two-hand command batches refresh it. Batch time starts before the first SDK call, so
SDK-call latency counts toward the deadline. Fresh feedback and missing-gain no-ops do
not refresh it. At or beyond the deadline, a read poll or late write faults the session
and attempts disable. Timeout faults prevent automatic re-enabling, even if a new command
arrives. Successful explicit release disarms the timer until a later successful startup.
Read-only feedback and pending-gain writes do not rearm it.

The timer is not armed on connection. Camera readiness and cold inference initialization
can take longer than the command timeout before the first command is available. Feedback
checks and cleanup responsibility still apply during this waiting period. A hand powered
externally before the first successful batch has no command-silence bound from this timer.
Select the timeout for the verified command cadence and scheduling delays in the deployment.
This configurable default is not a hardware watchdog guarantee. Host timeout enforcement
requires polling and SDK calls to make progress; it does not replace device protection
against a blocked SDK call, stopped process, or OS failure.

Faults, explicit release, and destruction **attempt** to disable both hands. Failed
disable calls are reported and remain pending for cleanup retries. One hand may
remain powered after a partial failure. A true release result means no disable was
needed or the SDK accepted all calls; it is not an independent physical-state check.
Cleanup responsibility starts when each SDK connection succeeds, even before this
session enables a motor. A failed connection does not authorize disabling that hand.
A successful release clears this responsibility. A later write reclaims it before
validation; reading feedback alone does not. Repeated release calls need no further
disable requests after a successful release and no new write.
Likewise, `enabled() == false` does not establish that both hands are unpowered.
Inspect failure diagnostics and confirm the power state on the robot before approaching
the hands. These semantics apply to automatic and explicit device selection.
