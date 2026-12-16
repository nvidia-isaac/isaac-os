# Ethernet packet transport helpers

`AfXdpSocket` provides native AF_XDP packet RX/TX with explicit zero-copy binding,
UMEM ownership and completion handling. `RawPacketQp` provides a libibverbs
raw-packet endpoint with hardware TX/RX completion timestamps. Its NIC must
support raw-packet queues, flow steering and completion timestamps.

The [mixed-criticality benchmark](../../applications/robot_control_benchmark_mixed_criticality/README.md)
uses AF_XDP on its controller and raw-packet queues on its external observer.
The controller opens its AF_XDP socket on its configured housekeeping CPU.
The socket cleanup thread inherits that CPU affinity so the driver can queue
cleanup work on the same CPU.

Install these Ubuntu networking development packages where each endpoint is built:

| Machine / build environment | Networking development packages |
| --- | --- |
| Controller (AGX Thor), full benchmark build | `libbpf-dev`, `libibverbs-dev`, `libxdp-dev` |
| Observer (external Linux machine), observer-only build | `libibverbs-dev` |

For the controller build instructions in the benchmark README, these packages are
already installed inside the Isaac OS development container. If building directly
on the controller host instead, install them on that host. The observer instructions
build directly on the observer machine, so install `libibverbs-dev` on that machine.

See the benchmark README for the remaining compiler, CMake and software requirements.
