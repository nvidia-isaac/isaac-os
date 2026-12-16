# Mixed-criticality robot-control benchmark

This robot-control benchmark runs a high-criticality Ethernet control loop
alongside a lower-criticality trajectory target generator and GPU workload.
An external Linux machine, acting as an emulated sensor, actuator and observer, sends sensor
states at 1 kHz and measures the hardware
round trip of matching actuator commands. The observer does not need a GPU.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    curve: linear
    nodeSpacing: 45
    rankSpacing: 10
    padding: 8
    wrappingWidth: 190
    subGraphTitleMargin:
      top: 0
      bottom: 0
---
flowchart LR
    %% Keep the original stacked workload lanes and left-to-right controller pipeline.
    %% Blank layout anchors and invisible links are not benchmark components or data paths.
    accTitle: Mixed-criticality robot-control benchmark topology
    accDescr: AGX Thor contains three stacked workloads: GPU contention, trajectory generation, and a real-time controller. The controller pipeline runs left to right, with its shared AF_XDP transport underneath. The external Linux sensor and actuator machine is below Thor.

    subgraph Observer["External Linux Machine — Emulated Sensor / Actuator"]
        Sensor("Emulated Sensor<br/>1 kHz<br/>Send state with tick ID")
        Actuator("Emulated Actuator<br/>Match ID<br/>record time · copy")
    end

    subgraph Thor["AGX Thor — System Under Test"]
        subgraph Control["Real-time Primary Controller"]
            ControlStart[" "]
            ControlEnd[" "]
            subgraph Transport["AF_XDP RX / TX — controller thread"]
                RXPort["RX →<br/>Receive Joints"]
                TXPort["Write Joints<br/>→ TX"]
            end
            subgraph Pipeline[" "]
            RX("Receive Joints<br/>AF_XDP RX<br/>Select latest state")
            subgraph IKGC[" "]
                IK("Motion Planner<br/>DLS inverse<br/>kinematics<br/>CPU or GPU<br/>GPU IK: 4 SMs<br/>Alone / GC-Isolated")
            end
            Limit("Joint Limiter<br/>Clamp to safe<br/>range / step")
            TX("Write Joints<br/>AF_XDP TX<br/>Original tick ID")
            end
        end
        subgraph Target["Trajectory Target Generator · Isolated CPU · Normal"]
            TargetEnd5[" "]
            TargetStart1[" "] ~~~ TargetStart2[" "] ~~~ TargetStart3[" "]
            Pose("Target Pose · 137 Hz<br/>Circular trajectory<br/>6-DOF pose")
            TargetStart3 ~~~ Pose
            Pose ~~~ TargetEnd1[" "] ~~~ TargetEnd2[" "] ~~~ TargetEnd3[" "] ~~~ TargetEnd4[" "]
        end
        subgraph Load["Co-running GPU Contention Workload · Isolated CPU · Normal"]
            LoadEnd6[" "]
            LoadStart[" "]
            subgraph LoadGC["Isolated load Green Context: 8 SMs"]
                Matrix("Matrix Multiply<br/>13 Hz<br/>30 × 4096² BF16<br/>FP32 accum.")
            end
            Publish("Check Result<br/>/ Publish<br/>Publish fixed<br/>trajectory specification")
            LoadStart ~~~ Matrix
            Publish ~~~ LoadEnd1[" "] ~~~ LoadEnd2[" "] ~~~ LoadEnd3[" "] ~~~ LoadEnd4[" "] ~~~ LoadEnd5[" "]
        end
    end

    Sensor -->|STATE +<br/>tick ID| RXPort
    RXPort --> RX
    RX -->|Joint states| IK
    IK -->|Joint<br/>setpoints| Limit
    Limit -->|Joint<br/>commands| TX
    TX --> TXPort
    TXPort -->|COMMAND +<br/>same tick ID| Actuator
    Actuator -->|Applied positions become<br/>the next sensor feedback| Sensor
    Matrix -->|Job complete| Publish
    Publish -->|Latest completed<br/>specification| Pose
    RX -->|Latest<br/>joint states| Pose
    Pose -->|Latest<br/>target pose| IK
    RX -.-|Controller latency| TX
    Sensor -.-|External HW RTT| Actuator

    classDef op fill:#76B900,stroke:#3F8500,stroke-width:2px,color:#fff
    classDef io fill:#CFFF40,stroke:#76B900,stroke-width:2px,color:#1A1A1A
    classDef hw fill:#1DBBA4,stroke:#0D8473,stroke-width:2px,color:#fff
    classDef group fill:#FEEEB2,stroke:#F9C500,stroke-width:3px,color:#1A1A1A
    classDef gc fill:#fff,stroke:#76B900,stroke-width:2px,stroke-dasharray:5 5,color:#1A1A1A
    class Matrix,Publish,Pose,RX,IK,Limit,TX op
    class RXPort,TXPort io
    class Sensor,Actuator hw
    class Thor,Observer group
    class Load,Target,Control,Transport io
    class LoadGC,IKGC gc
    linkStyle default stroke:#76B900,stroke-width:3px
    linkStyle 25,26 stroke:#3F8500,stroke-width:2px,stroke-dasharray:5 5

    classDef layout fill:transparent,stroke:transparent,color:transparent
    class TargetStart1,TargetStart2,TargetStart3,TargetEnd1,TargetEnd2,TargetEnd3,TargetEnd4,LoadStart,LoadEnd1,LoadEnd2,LoadEnd3,LoadEnd4,LoadEnd5 layout

    class Pipeline layout
    linkStyle 0,1,2,3,4,5,6,7,8,9,10,11,12 stroke:transparent,stroke-width:0,fill:none

    %% Layout-only links align the workload boundaries with the external machine.
    ControlStart ~~~ RXPort
    TXPort ~~~ ControlEnd
    TargetEnd4 ~~~ TargetEnd5
    LoadEnd5 ~~~ LoadEnd6
    class ControlStart,ControlEnd,TargetEnd5,LoadEnd6 layout
    linkStyle 27,28,29,30 stroke:transparent,stroke-width:0,fill:none
```

Solid arrows show data flow. Dashed lines mark the measurement endpoints:
controller latency spans AF_XDP RX dequeue to AF_XDP TX submission; external
hardware RTT spans sensor signal transmission to receipt of matching actuator
feedback.

On AGX Thor, `mixed_criticality_controller` runs the Holoscan graph. The real-time
controller is feedback-driven at 1 kHz on an isolated CPU with FIFO priority 10.
Its thread solely owns both AF_XDP RX/TX rings, with no interthread handoff;
RX and TX in the diagram are ports of that same thread. The trajectory target
generator and co-running GPU workload each run on an isolated CPU with normal
scheduling. Contended cases add six `stress-ng` workers on isolated CPUs.

The dashed GPU enclosures show the isolated allocations. In the isolated GPU-IK
case, CUDA Green Contexts assign 4 SMs to GPU IK and 8 SMs to the GPU workload,
with no overlap. In the shared case, both GPU tasks use the full GPU.

On the external Linux machine, `mixed_criticality_observer` performs minimal
sensor/actuator emulation and hardware timestamp capture on an isolated CPU at
FIFO priority 90. The hosts connect through an Ethernet DAC, using AF_XDP on
AGX Thor and a compatible raw-packet/hardware-timestamp NIC on the observer.
The observer does not require a GPU.

| Workload | Task type | Rate | Implementation |
| --- | --- | --- | --- |
| Real-time controller | High-criticality | One selected state at a time, offered at 1 kHz | Receive joints → CPU or GPU inverse kinematics (IK) → joint limiter → transmit command, on one FIFO thread |
| Target pose producer | Low-criticality | 137 Hz | Reuses the latest joints and complete trajectory specification |
| Co-running GPU load | Low-criticality | 13 Hz | 30 serial 4096 × 4096 BF16 GEMMs, with FP32 accumulation |
| External sensor/actuator observer | Not applicable | 1 kHz | Sends states independently of replies; matches returned tick IDs and updates seven joint positions |

The controller and target producer reuse complete snapshots. Neither waits for
new data from a lower-rate workload. The GPU load has one burst in flight and
coalesces late timer activations. Counts and scheduled timestamps remain in the raw data.

## Results

<details>
<summary>Jetson AGX Thor Benchmark Configuration</summary>

| Area | Tested configuration |
| --- | --- |
| Campaign | November 23–24, 2026. Five-minute standalone GPU baseline, then six one-hour cases. CPU IK ran first, followed by GPU IK. Each ran Alone, Contended (Shared GPU), then Contended (GC-Isolated). |
| Controller | AGX Thor, JetPack 7.2.2, Jetson Linux R39.2.2, kernel `6.8.12-1029-rt-tegra` with PREEMPT_RT, Holoscan 5.1.0, CUDA 13.2.51 |
| Observer | External Linux host with a ConnectX-7 NIC and hardware transmit and receive timestamps |
| CPU and power | Both hosts used CPUs 0–7 for housekeeping and 8–13 for isolation. The controller ran on CPU 13 at FIFO 10, in 120 W mode with fixed clocks. The observer ran on CPU 8 at FIFO 90 with a fixed CPU clock. |
| Ethernet | Direct 10 Gb/s full-duplex DAC, MTU 1466. The controller used native AF_XDP zero-copy on RX queue 2 with MGBE interrupt coalescing disabled. Holoscan used a sleeping waitset, with a 1 µs receive timer and 1 µs AF_XDP socket busy polling. |
| Contention and GPU isolation | Both contended cases ran six `stress-ng` workers on controller CPUs 8–13. The GPU IK isolated case verified separate Green Contexts of 4 SMs for IK and 8 SMs for the GPU workload. |
| Build identity | Runner revision `3bce8fd2`. Both endpoints ran binaries built from `fa7c6ab7`. The changes between those revisions were documentation only. |

These recorded results do not establish reproduction with the supported x86_64
observer setup described below.



The reference setup does not yet document cable and adapter part numbers,
physical-port/lane mappings, autonegotiation settings, or ConnectX driver and
firmware versions. Confirm these details for a working pair of endpoints before
selecting replacement hardware. The link checks below verify a new setup.

TODO: Add the reference controller kernel image or build instructions, its full
`.config`, and the matching NVIDIA kernel modules. The release string alone does
not identify these artifacts.

</details>

### Reproducing the reference results

Use the reference results for this networked benchmark. Match the workload,
measurement duration, timestamp definitions, and sample exclusions. Compare each
configuration with its corresponding reference case.

1. **Compare tail latency across cases.** Within the same campaign, compare CPU IK
   and GPU IK separately. Use cases with matching measurement durations and valid
   workload evidence, and check delivery coverage. For both External Hardware RTT
   and Real-time Primary Controller Latency, Contended (Shared GPU) must be higher
   than both Alone and Contended (GC-Isolated) at p99, p99.9, p99.99, and maximum.
2. **Check the mean and median against the reference.** For each configuration,
   the absolute difference from the matching reference value must be within the
   tolerance below. Apply the tolerance separately to the mean and median.

   | Metric | Tolerance |
   | --- | ---: |
   | Real-time Primary Controller Latency | Larger of 2 µs or 20% of the reference value |
   | External Hardware RTT | Larger of 4 µs or 10% of the reference value |

Tail spread, when reported, is `p99.99 − p99` in µs for the same run and metric.
Apply the two reproduction criteria when comparing results with a reference.
The campaign's validation status describes the checks on an individual run.

The tables use the November 23–24, 2026 JetPack 7.2.2 campaign described above.
This is one complete reference campaign. The acceptance tolerances are provisional
until independent repeats establish repeatability. All latency values are in microseconds.

#### External Hardware RTT

| IK | Case | Avg | Stddev | p50 | p99 | p99.9 | p99.99 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Alone | 31.1 | 2.0 | 30.4 | 35.8 | 45.4 | 48.4 | 63.9 |
| CPU | Contended (Shared GPU) | 38.8 | 11.6 | 32.9 | 65.7 | 78.3 | 85.6 | 106.3 |
| CPU | Contended (GC-Isolated) | 31.8 | 2.5 | 31.0 | 45.3 | 48.1 | 51.0 | 57.3 |
| GPU | Alone | 74.9 | 1.0 | 74.8 | 78.0 | 82.4 | 91.6 | 98.0 |
| GPU | Contended (Shared GPU) | 745.6 | 924.9 | 71.2 | 3,410.3 | 3,944.7 | 4,529.6 | 5,324.0 |
| GPU | Contended (GC-Isolated) | 76.8 | 4.2 | 75.8 | 100.5 | 106.5 | 111.0 | 126.5 |

#### Real-time Primary Controller Latency

| IK | Case | Avg | Stddev | p50 | p99 | p99.9 | p99.99 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Alone | 9.4 | 1.0 | 9.2 | 10.7 | 20.2 | 20.8 | 22.4 |
| CPU | Contended (Shared GPU) | 15.7 | 9.4 | 9.9 | 35.8 | 48.2 | 48.8 | 51.5 |
| CPU | Contended (GC-Isolated) | 10.0 | 1.4 | 9.8 | 20.1 | 20.7 | 21.1 | 22.3 |
| GPU | Alone | 54.2 | 0.8 | 54.1 | 57.0 | 58.9 | 68.1 | 76.0 |
| GPU | Contended (Shared GPU) | 577.1 | 760.2 | 46.8 | 2,637.7 | 3,318.6 | 4,152.0 | 4,382.4 |
| GPU | Contended (GC-Isolated) | 55.7 | 4.0 | 54.8 | 79.4 | 85.2 | 89.0 | 103.2 |

Shared GPU had higher tail latencies than both Alone and GC-Isolated for each
IK backend. The GPU IK Shared GPU case returned commands for 86.9% of sent
states. Each other case returned commands for 100.0%.

## Run the benchmark

### Machines and software

Complete these checks before building. The package commands below are for
Ubuntu 24.04. If one machine fills multiple roles, follow each role's steps.
First confirm that the observer has a 10 Gb/s-capable port with hardware RDMA
and transmit/receive timestamps. A host with only 1 Gb/s ports cannot reproduce
this benchmark's reference setup.

#### Controller (AGX Thor)

Use JetPack 7.2.2 or later with a PREEMPT_RT kernel built with
`CONFIG_XDP_SOCKETS=y`. The platform MGBE driver must support native AF_XDP
zero-copy; see [Jetson AF_XDP support](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/Kernel/AF_XDP.html).
A custom RT or tickless kernel must also enable AF_XDP sockets. The benchmark
requires native zero-copy at socket setup. The controller and host configuration
helper run with `sudo -n` for real-time scheduling, locked memory, AF_XDP, and
host configuration.

Before building, check the running controller kernel:

```bash
uname -r
if [ -r /proc/config.gz ]; then
    zgrep -E 'CONFIG_(PREEMPT_RT|NO_HZ_FULL|RCU_NOCB_CPU|XDP_SOCKETS)(=| )' /proc/config.gz
else
    grep -E 'CONFIG_(PREEMPT_RT|NO_HZ_FULL|RCU_NOCB_CPU|XDP_SOCKETS)(=| )' "/boot/config-$(uname -r)"
fi
```

Expect all four options to be `y`. A line ending in `is not set` means that
feature is disabled. If the configuration is unavailable, make the exact running
kernel's configuration readable at one of these paths before continuing.
See [Prepare the two hosts](#prepare-the-two-hosts) for kernel and boot setup.

Install the host tools and Ethernet runtime libraries:

```bash
sudo apt-get update
sudo apt-get install -y curl ethtool git iproute2 libbpf1 libxdp1 \
  openssh-server python3 stress-ng sudo util-linux
```

Set up Docker, NVIDIA Container Toolkit, and uv using
[Build and run](../../docs/how-to/build_and_run.mdx#prerequisites).
The Isaac OS development container supplies Holoscan SDK 5.1.0, CUDA 13 with
cuBLAS, and `libbpf-dev`, `libibverbs-dev`, and `libxdp-dev`. Before running
the controller, make the matching Holoscan, CUDA, and cuBLAS runtime libraries
available on its host as described under [Build](#build).

```bash
dpkg-query -W nvidia-l4t-core libbpf1 libxdp1
cat /sys/kernel/realtime
python3 --version
stress-ng --version
docker info --format '{{json .Runtimes}}'
uv --version
sudo nvpmodel -q
sudo jetson_clocks --show
```

Expect `1` from `/sys/kernel/realtime`, Python 3.10 or newer, and an `nvidia`
Docker runtime. Verify the power mode and available clock settings for your
platform. The reference uses 4 SMs for GPU inverse kinematics and 8 SMs for the
co-running GPU load. JetPack 7.1 may reject that split. The short run checks the
requested allocation and records it in the execution plan.
An unsupported allocation stops the trial. Check the case log and execution plan.

#### Observer (external Linux host)

The supported external observer is an x86_64 Linux machine with a ConnectX NIC.
Install and configure the NIC for the workstation before following these steps.
Confirm the card, cable and any adapter support the benchmark's 10 Gb/s link.
The observer uses libibverbs raw-packet queues and NIC hardware transmit/receive
timestamps to measure Ethernet round-trip latency. It requires a hardware verbs
provider, 8,192-entry queues and flow steering. Its `rdma_device` identifies the
NIC's verbs device. The controller uses AF_XDP; the benchmark exchanges
Ethernet/IPv4/UDP packets and does not perform remote-memory RDMA transfers.
The observer runs on the CPU without CUDA or Holoscan. The observer and host
configuration helper run with `sudo -n` for real-time scheduling, locked memory,
raw-packet access and host configuration.



```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ethtool git ibverbs-providers \
  ibverbs-utils iproute2 libcli11-dev libibverbs-dev openssh-server \
  pkg-config python3 sudo util-linux
```

`ibverbs-utils` supplies `ibv_devices` and `ibv_devinfo`. Verify the observer's
build and diagnostic tools:

```bash
uname -m
python3 --version
c++ --version
cmake --version
pkg-config --modversion libibverbs
command -v ibv_devices ibv_devinfo rdma
```

Expect Python 3.10 or newer, a C++20 compiler, and CMake 3.20 or newer.

#### Benchmark link and NIC checks

Connect the endpoints directly with a compatible 10 GbE Ethernet DAC, without a
switch. Choose cables and adapters supported by both endpoints. Use the compatibility list for
your NIC family and firmware. For ConnectX-6 Dx, see the **10GbE Cables** section
in [Validated and supported cables and switches](https://networking-docs.nvidia.com/connectx6dxfwrn/22481000/validated-and-supported-cables-and-switches).

Use a separate management network for SSH. Record the cable and any adapter or
breakout part numbers, the physical connector and lane at each end, and their
Linux interface names.
On the controller, identify the lane's `mgbeN_0` interface; do not assume that
the connected lane is `mgbe0_0`. On the observer, identify the ConnectX port and
its RDMA device/port mapping.

The Thor [QSFP configuration guide](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/Kernel/Enable25GbEthernetOnQSFP.html)
describes the platform's 10 and 25 Gb/s modes. This benchmark's reference uses
10 Gb/s. The guide's 25 Gb/s procedure and cable examples do not establish a
working 10 Gb/s connection to a ConnectX port.

On **each endpoint**, identify the interface connected to the benchmark cable.
Replace `INTERFACE` below with that interface name and save the outputs with your
setup notes. Use the same name in `controller.interface` or `observer.interface`
when preparing the campaign configuration.

```bash
cat /etc/os-release
uname -r
ip -brief link
ip -details link show dev INTERFACE
sudo ethtool INTERFACE
sudo ethtool -i INTERFACE
sudo ethtool --show-fec INTERFACE
test -c /dev/cpu_dma_latency && printf '%s\n' 'CPU latency device is available.'
```

For the reference configuration, both ends must report `Speed: 10000Mb/s`,
`Duplex: Full`, and `Link detected: yes`. Record the supported and advertised
link modes, autonegotiation, FEC, and NIC driver/firmware versions at both ends.
If a driver does not support a query such as `ethtool --show-fec`, record that
result and confirm the setting from the platform configuration; an unsupported
query does not mean FEC is disabled.
The port and lane configurations must be compatible; a detected cable is not
proof of a working Ethernet link.
If the test interface is administratively down, bring it up with
`sudo ip link set dev INTERFACE up` and repeat the link check. Set the reference
MTU and FEC under
[Prepare the two hosts](#prepare-the-two-hosts).

<details>
<summary>If the link stays down or repeatedly drops</summary>

Stop setup until both endpoints have a stable 10 Gb/s full-duplex link. Capture
the outputs above and these diagnostics on both hosts:

```bash
sudo ethtool -m INTERFACE
sudo ethtool -S INTERFACE
sudo journalctl -k -b --no-pager
```

Module EEPROM access (`ethtool -m`) is optional and may be unsupported; use the
cable label for its part number in that case. Check for remote faults and link
transitions in the counters and kernel log. Compare the cable, lane mode,
advertised speeds, autonegotiation, and FEC at both ends with the hardware's
supported configuration. If forcing a speed with `ethtool -s` returns
`Invalid argument`, that command did not configure the link. Confirm the
platform and peer-port configuration before trying another setting.

Save the controller's `dpkg-query -W nvidia-l4t-core` output as well. A run on
Jetson Linux R39.2.1 or a different kernel does not match the R39.2.2 reference
above. Provide these version and link records when requesting platform support.

</details>



On the **observer**, check the capabilities and RDMA mapping of the selected
`INTERFACE`. Replace `DEVICE` and `PORT` with its RDMA device and port number from
`rdma link show`. Use those values in `observer.rdma_device` and
`observer.rdma_port` in the campaign configuration:

```bash
sudo ethtool -T INTERFACE
rdma link show
ibv_devices
ibv_devinfo -d DEVICE -i PORT -v
```

Set the observer fields in `hosts.json` from these outputs:

| Field | Value |
| --- | --- |
| `observer.interface` | Linux network-interface name from `ip -brief link` |
| `observer.rdma_device` | Hardware device mapped to that interface by `rdma link show` |
| `observer.rdma_port` | Port number for that device from `rdma link show` |

The example names `enp1s0f0np0` and `mlx5_0` are placeholders. Use the actual
mapping; the RDMA port number need not match the physical socket number.

| Before building | What to verify |
| --- | --- |
| Both endpoints | The test-link ports are up at 10 Gb/s full duplex. A separate interface carries management traffic. The CPU latency device is available. |
| Controller | The selected port uses the platform's native AF_XDP-capable MGBE driver. The kernel runs PREEMPT_RT with `CONFIG_XDP_SOCKETS=y`. |
| Observer timestamping | The selected port lists `hardware-transmit`, `hardware-receive`, and `hardware-raw-clock` in `ethtool -T`. |
| Observer RDMA | `rdma link show` maps the selected netdev to an active hardware device and port. `ibv_devinfo` shows `link_layer: Ethernet` and `max_qp_wr` of at least 8,192. |

These checks identify the link and advertised NIC capabilities. They do not
prove that the benchmark can create raw-packet queues or obtain completion
timestamps through libibverbs. After building, the [short run](#configure-and-run)
checks actual AF_XDP zero-copy, observer raw-packet queue creation and completion
timestamps, and effective CPU and IRQ placement. Continue to a full campaign
only after that run succeeds.

#### Management host

The management host may be either endpoint or a separate machine. An x86_64
management host can run the campaign over SSH to an AGX Thor controller and an
x86_64 ConnectX observer. It does not need CUDA or Holoscan. Use Python 3.10 or
newer, Git, and an SSH client. Install the plotting packages if you plan to
generate figures on this host.

```bash
sudo apt-get update
sudo apt-get install -y git openssh-client python3
# Optional for plotting:
sudo apt-get install -y python3-matplotlib python3-numpy

python3 --version
git --version
command -v ssh scp
```

Set up key-based SSH to both endpoints. On each endpoint, configure
noninteractive sudo for the benchmark binaries, host configuration helper,
and process-management commands used by the runner. Check SSH and inspect the
allowed sudo commands from the management host. Replace the SSH destinations
below with the values used for `controller.ssh` and `observer.ssh` in your
configuration:

```bash
ssh -o BatchMode=yes user@controller.example 'python3 --version && sudo -n -l'
ssh -o BatchMode=yes user@observer.example 'python3 --version && sudo -n -l'
```

Both endpoints must accept key-based SSH without a password prompt. The sudo
command list helps inspect the policy; it does not prove that the campaign can
run. The campaign's startup checks test the required command families.

### Noninteractive administrator access

The controller and observer SSH accounts must each be authorized to run the
benchmark through `sudo -n`, on personal machines as well as shared hosts.
SSH keys and interactive sudo access are not sufficient. The runner checks root
Python execution, binary build information and dependency inspection on both
hosts before staging helpers or changing host settings. Errors identify the
host and command. If these startup checks fail, no results directory or
`status.json` is created; read the terminal error for details.
`--check-config` remains local and does not check permissions.

The runner executes copied Python helpers, inline Python and child commands as
root. It requires a trusted benchmark account; allowing passwordless Python is
effectively unrestricted root access. Ask the host administrator to authorize
this setup. The runner does not install sudoers rules, and its initial checks do
not prove that every later command matches an argument-specific sudo policy.

If a remote command reports `sudo: a password is required`, have the host
administrator configure the required access for that endpoint's SSH account.
Running the management script with local `sudo` does not grant remote access.

Inspect permissions on the actual endpoints, using the SSH targets from your
configuration. Enter each endpoint account's password when prompted:

```bash
ssh -t user@controller.example 'hostname; sudo -l'
ssh -t user@observer.example 'hostname; sudo -l'
```

Keep the required sudo access on both endpoints until the campaign has stopped
and host restoration has completed. If access was granted temporarily, have the
endpoint administrator remove that temporary access afterward.

### Build

Use a Git checkout on each build machine. The commands below capture the exact
build and install invocation, its combined output, the source commit and local
edits across the repository, and the SHA-256 of the installed executable. For
each rebuild, choose a fresh install prefix and build-record directory. Review
local changes and build output before sharing a campaign archive.

**Controller machine (AGX Thor):** run from the Isaac OS repository root on this
machine. Follow the repository's [build instructions](../../docs/how-to/build_and_run.mdx)
to install the CLI and build its development container. The container already
includes the Ubuntu networking development packages `libbpf-dev`, `libibverbs-dev`
and `libxdp-dev`; they are needed inside the controller's build environment.
The controller runs directly on the AGX host. Enable runtime packaging to install
its matching Holoscan, HoloMQ and iceoryx2 libraries beside the executable. The
host still supplies JetPack's CUDA driver, CUDA runtime and cuBLAS, Linux system
libraries, and the networking packages listed above. Packaging reports the
required host libraries in `share/mixed-criticality/runtime.json`.

Build the development image and print its immutable image ID:

```bash
./isaac_os build-container robot_control_benchmark_mixed_criticality --img isaac-mixed-criticality:runtime
docker image inspect --format '{{.Id}}' isaac-mixed-criticality:runtime
```

Replace each `sha256:IMAGE_ID` below with that complete ID. Use the same image for
building and installing. Choose fresh host and staging install directories for
each build. The image supplies `patchelf`, which adjusts only staged executable
and library copies so they can find their installed dependencies.

```bash
python3 applications/robot_control_benchmark_mixed_criticality/scripts/build_record.py \
  --role controller \
  --binary /opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_controller \
  --output /var/tmp/mixed-criticality-build/controller \
  -- bash -ex -c '
    ./isaac_os build robot_control_benchmark_mixed_criticality --img sha256:IMAGE_ID --no-docker-build \
      --configure-args=-DMIXED_CRITICALITY_INSTALL_RUNTIME=ON \
      --configure-args=-DMIXED_CRITICALITY_RUNTIME_IMAGE=sha256:IMAGE_ID
    ./isaac_os run-container robot_control_benchmark_mixed_criticality --img sha256:IMAGE_ID --no-docker-build -- cmake --install build/robot_control_benchmark_mixed_criticality --prefix /workspace/isaac_os/build/mixed-runtime-install
    sudo mkdir -p /opt/mixed-criticality
    sudo cp -a build/mixed-runtime-install/. /opt/mixed-criticality/
    sudo chown -R root:root /opt/mixed-criticality
  '
```

Copy the complete installation, including `bin/`, `lib/` and `share/`. The
build-record command verifies the installed runtime without temporary `LD_*`
settings, then records the executable's build identity. Its `runtime.json`
records the image ID and library checksums. Packaging fails on missing SDK
libraries or dependencies outside its supported library list; resolve the
reported dependency before retrying.

Check the installed executable's runtime dependencies and build identity on
the controller host:

```bash
ldd /opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_controller
/opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_controller --build-info
```

All dependencies must resolve, with no `not found` entries. Confirm the reported
endpoint, source revision and Holoscan version match the build. Before starting
a campaign, repeat the checks from the management machine using the configured
controller SSH account:

```bash
ssh -o BatchMode=yes user@controller.example 'sudo -n ldd /opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_controller'
ssh -o BatchMode=yes user@controller.example 'sudo -n /opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_controller --build-info'
```

Holoscan, HoloMQ and iceoryx2 must resolve inside `/opt/mixed-criticality/lib`.
Resolve any missing host prerequisites before retrying. The campaign verifies
the installed runtime against the controller build record before changing host
settings and saves the verified library paths and checksums with the results.
Older controller records without `runtime.json` must be regenerated through the
build/install command above.

Complete the [30-second campaign](#configure-and-run) before a full run. Dependency
and build-information checks do not exercise GPU initialization or the Holoscan
graph. The runtime packaging has automated relocation tests; the current build
still needs validation on the target AGX software stack.

**Observer machine (external Linux host):** build with the host toolchain
installed under [Machines and software](#machines-and-software). Use a checkout
of the same revision:

```bash
python3 applications/robot_control_benchmark_mixed_criticality/scripts/build_record.py \
  --role observer \
  --binary /opt/mixed-criticality/bin/robot_control_benchmark_mixed_criticality_observer \
  --output /var/tmp/mixed-criticality-build/observer \
  -- bash -ex -c '
    cmake -S applications/robot_control_benchmark_mixed_criticality -B build/mixed-observer -DMIXED_CRITICALITY_OBSERVER_ONLY=ON -DISAAC_BUILD_TESTS=ON
    cmake --build build/mixed-observer -j4
    ctest --test-dir build/mixed-observer --output-on-failure
    sudo cmake --install build/mixed-observer --prefix /opt/mixed-criticality
  '
```

The observer-only build does not enable CUDA or find Holoscan. Run each executable
with `--help` to list its explicit endpoint, CPU, workload and output options.
Run either executable with `--build-info` to print its embedded source revision,
checkout state and build toolchain. The controller also reports the Holoscan
version it was compiled against. If builds and runs use different machines, copy
the complete build-record directory to the corresponding runtime endpoint.

### Prepare the two hosts

Follow [Optimize your host](../../docs/how-to/optimize_your_host.mdx) for CPU
isolation and interrupt setup. The benchmark runner does not change boot settings
or reboot either machine.

**Controller boot settings:** back up `/boot/extlinux/extlinux.conf`. In that file,
find the boot entry selected by `DEFAULT`. Append the following options to its
existing `APPEND` line, on the same line, preserving the existing arguments:

```text
isolcpus=managed_irq,domain,8-13 nohz_full=8-13 rcu_nocbs=8-13 rcu_nocb_poll nohz=on irqaffinity=0-7
```

This example reserves CPUs 8–13 for benchmark work and CPUs 0–7 for housekeeping.
Reboot the controller after saving the file. After reconnecting, verify the active
settings and isolated CPUs:

```bash
cat /proc/cmdline
cat /sys/devices/system/cpu/isolated
cat /sys/devices/system/cpu/nohz_full
```

**Observer boot settings:** choose an available CPU for the observer and separate
CPUs for housekeeping. Adapt the isolation options and `config/example.json` to
its core count; the example configuration uses CPU 8. On a GRUB-based Linux host,
back up `/etc/default/grub`, add the corresponding options inside
`GRUB_CMDLINE_LINUX` without removing existing options, run `sudo update-grub`,
and reboot. If the observer uses a different bootloader, follow that platform's
kernel command-line instructions. After reboot, run the verification commands
above on the observer as well.

Both kernels must enable `CONFIG_NO_HZ_FULL=y` and `CONFIG_RCU_NOCB_CPU=y`,
and the effective `nohz_full` mask must include all configured isolated CPUs.
The controller must run PREEMPT_RT and enable `CONFIG_XDP_SOCKETS=y`. The
observer does not need AF_XDP sockets. Set `observer.require_preempt_rt` to `true`
if the observer must also run PREEMPT_RT. Use the host guide to keep unrelated
processes on housekeeping CPUs.

The campaign reads `/proc/config.gz`, with `/boot/config-$(uname -r)` as a
fallback. If AF_XDP socket support is disabled or cannot be verified, controller
preflight stops the campaign before temporary host settings are applied. Read
`controller-preflight.json` in the results directory for the finding and kernel
configuration source. The short run must still verify native zero-copy on the
selected driver and queue.

If preflight reports disabled AF_XDP support, install or rebuild the kernel and
matching NVIDIA modules with `CONFIG_XDP_SOCKETS=y`, preserving the required RT,
tickless and RCU settings. Boot arguments cannot enable a missing kernel feature.
Follow the platform
[kernel build instructions](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/Kernel/KernelCustomization.html)
and [RT kernel guidance](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/Kernel/RealTimeKernel.html).
Reboot, repeat the controller kernel check above, then rerun the short campaign
with a new output directory.

If support is unverified, make the running kernel's configuration readable at
one of the paths above and retry. Do not substitute a different kernel's
configuration to pass the check.

Select the controller's 120 W power mode with `nvpmodel` if the platform provides it.
Mode numbers can differ by release. Inspect `sudo nvpmodel -q` and the platform's mode
configuration before selecting a mode. Record a different mode as a different setup.

Assign static test-link addresses. The following are representative benchmark-network
addresses, not addresses from the recorded experiment. The interface names match
`config/example.json`; replace them with the ports identified in
[Benchmark link and NIC checks](#benchmark-link-and-nic-checks), and use those
same names in your campaign configuration:

```bash
# Controller host
sudo ip address add 198.18.0.1/24 dev mgbe0_0
sudo ip link set dev mgbe0_0 mtu 1466 up
# Observer host
sudo ip address add 198.18.0.2/24 dev enp1s0f0np0
sudo ip link set dev enp1s0f0np0 mtu 1466 up
```

Verify a stable 10 Gb/s full-duplex link with FEC disabled at both ends for the
reference configuration. Use the NICs' supported settings; autonegotiation can
differ between endpoints. Check
`ethtool INTERFACE` and `ethtool --show-fec INTERFACE` on each host.
On the controller's MGBE port, disable interrupt coalescing before the trial.
Replace `mgbe0_0` below with the selected controller interface. Save the original
coalescing settings for restoration. Some drivers require the test interface to
be down while changing them:

```bash
ethtool -c mgbe0_0 > mgbe0_0-coalescing-before.txt
sudo ip link set dev mgbe0_0 down
sudo ethtool -C mgbe0_0 rx-usecs 0 rx-frames 0 tx-usecs 0 tx-frames 0
sudo ip link set dev mgbe0_0 up
ethtool -c mgbe0_0
```

Keep the management connection on a different interface. Record and restore these
manual network and power settings yourself; the runner does not change them.

**Storage and reporting resources:** for a campaign with six one-hour cases, plan
for 16 GiB of available RAM and 20 GiB of free disk on the management host, plus
10 GiB of free disk on each endpoint. Reporting one hour-long case has used about
7 GiB of RAM with 1.1 GiB of raw inputs. The endpoints retain their raw records
after collection. These are planning allowances; usage varies with run length
and delivery rate. Process reports one case at a time on a memory-limited host.

### Configure and run

**Benchmark runner:** [scripts/campaign.py](scripts/campaign.py) is the Python
script that runs the full experiment from the management host. It connects to
both machines over SSH, applies temporary host settings, starts the controller
and observer, runs the standalone GPU-load baseline and six benchmark cases,
collects results, and restores temporary settings when it exits. The management
host can be the controller, the observer or a separate machine.

Run the following commands in Bash from the Isaac OS repository root on the
management host. Replace `/path/to/...` with your actual paths. Keep the
configuration and results outside the checkout.

**Prepare the configuration.** For a new configuration, copy the
[example configuration](config/example.json) to an existing directory:

```bash
cp applications/robot_control_benchmark_mixed_criticality/config/example.json /path/to/hosts.json
```

If you already have a configuration, use that file and skip the copy. Edit it to
set both SSH hosts, interface names, MAC addresses, test addresses, binary paths
and CPU assignments. Set each endpoint's `build_record` to its complete record
directory on that machine. Its manifest must identify the configured binary path.
Use `ip link` for actual MAC addresses and `ibv_devices` for the
observer's RDMA device name.

For new configurations, start with `rx_queue` set to `0` inside the `experiment`
object in `/path/to/hosts.json`. For existing configurations, keep the configured
`rx_queue` value. This excerpt shows the default for a new configuration; keep the
other configuration fields unchanged:

```json
{
  "experiment": {
    "rx_queue": 0
  }
}
```

Compare the controller's per-queue RX packet counters with `ethtool -S INTERFACE`
before and during the short run. Change `rx_queue` only when these counters show
sensor traffic arriving on a queue other than the configured one. Set it to that
queue's ID and retry the short campaign with `--config /path/to/hosts.json` and a
new output directory.
This setting selects the controller's receive queue. The reference campaign used
queue 2. A trial with no controller ingress is not a valid latency measurement.

The configuration, results and console log paths are on the management host.
Each endpoint's `binary`, `build_record` and `workdir` paths are on that endpoint.
Its `workdir` must be writable by its SSH account.

**Validate the configuration.**

```bash
python3 applications/robot_control_benchmark_mixed_criticality/scripts/campaign.py \
    --config /path/to/hosts.json --output /path/to/check \
    --seconds 30 --check-config
```

Expect `The configuration is valid. No host was contacted or changed.` This
validates local JSON only; it does not check SSH, sudo permissions, installed
binaries or hardware, or create the output directory.

**Run a short campaign.** Use a new output directory for each actual run,
including retries. Do not create that directory yourself; the runner creates it.

**If the controller is also the management host, use SSH or a text console.**
The runner stops the controller's display manager.

```bash
python3 applications/robot_control_benchmark_mixed_criticality/scripts/campaign.py \
    --config /path/to/hosts.json --output /path/to/smoke --seconds 30
```

This runs a 30-second standalone GPU profile and all six cases for 30 seconds
each, plus setup and cleanup. It checks setup; it does not establish reproduction
of the one-hour reference results.

**Check the results.** Before a full campaign, require `complete: true` in
`status.json`, an empty `errors` list in `restoration.json`, and passed validation
for every case and the GPU baseline. Read each case's `RESULTS.txt`, logs and
execution plan. Check for invalid packets, safety failures, missing timestamps,
incomplete windows and unexpected delivery counts. Keep failed runs for diagnosis.
Complete these checks before starting the six-hour run:

| Machine | Check | Expected result |
| --- | --- | --- |
| Both endpoints | `command -v python3 sudo ip ethtool`; `test -c /dev/cpu_dma_latency`; `df -h /var/tmp` | Required tools and CPU idle-latency device exist; enough space for raw data |
| Both endpoints | `ip link show INTERFACE`; `ethtool INTERFACE`; `ethtool --show-fec INTERFACE` | Link up at 10 Gb/s, full duplex, MTU 1466, FEC disabled |
| Controller | `ethtool -c INTERFACE`; `ethtool -S INTERFACE` before and after the short run | Coalescing disabled; incoming sensor packets reach the configured RX queue |
| Controller | `command -v stress-ng jetson_clocks nvpmodel`; `sudo nvpmodel -q`; saved clock readbacks | Tools present; selected 120 W power mode and fixed performance clocks |
| Observer | `ibv_devices`; `ibv_devinfo -d DEVICE -i PORT`; short-run observer log and counters | Configured RDMA device exists; raw queues and hardware transmit/receive timestamps work |
| Both endpoints | Short-run placement and host JSON files | Requested isolated CPUs and scheduling priorities; NIC IRQs on housekeeping CPUs |
| Management host | Short-run `RESULTS.txt`, `stress-status.json` and logs for each case | Complete measurement windows, valid stress evidence for contended cases, no transport or workload failures |

Use the configured `INTERFACE`, RDMA `DEVICE` and `PORT`. The benchmark
socket setup verifies controller zero-copy and observer timestamp support during
the short run. A missing hardware timestamp or no controller ingress requires
investigation before the full run. Inspect the saved clock and IRQ readbacks after
binding the transports; settings observed before binding can change.

**Configuration used for the reference experiments:** AGX Thor controller and
an external ConnectX observer on a direct 10 Gb/s Ethernet link, with 1 kHz
state traffic, the controller's sleeping waitset, and the 4/8-SM GPU split.
The example configuration gives the workload, placement and trimming settings.
Each new campaign records the effective settings and build identities for its own
endpoints. Use those records when comparing results.

**Run the full campaign.** Omit `--seconds` to use the configured duration.
The example specifies 3,600 seconds per case. Use a new output directory and log
file, and make sure the log file's parent directory exists:

```bash
nohup python3 -u applications/robot_control_benchmark_mixed_criticality/scripts/campaign.py \
    --config /path/to/hosts.json --output /path/to/full-run \
    > /path/to/campaign.log 2>&1 &
```

The standalone GPU-load baseline runs for 300 seconds. Six controller cases follow:

| Backend | Alone | Contended (Shared GPU) | Contended (GC-Isolated) |
| --- | --- | --- | --- |
| CPU IK | No GPU or CPU contention workload | Unrestricted GPU load + CPU stress | 8-SM GPU load + CPU stress |
| GPU IK | 4-SM GPU IK, no GPU or CPU contention workload | IK and load share the GPU + CPU stress | 4-SM GPU IK and separate 8-SM load + CPU stress |

CPU IK performs four FP64 DLS iterations from one state. GPU IK searches 1,024 FP32
seeds with four iterations each. These are different workloads, not equal-work
CPU/GPU speed comparisons. The co-running GPU contention workload executes the
same burst of 30 matrix multiplications in both the Shared GPU and GC-Isolated
cases, for both IK backends. Do not tune that workload separately to obtain
matching durations.

The runner:

- Reuses the shared host checks for CPU isolation and kernel evidence on both
  machines. The controller also records the Thor power, clock and platform checks.
  The observer records the RDMA device and NIC timestamp capabilities.
- Saves temporary host settings and holds a CPU idle-latency request while children run.
- Stops the controller display manager and irqbalance, sets CPU performance clocks,
  and invokes `jetson_clocks` on the controller when available.
- Pins the controller to CPU 13/FIFO 10, target producer to CPU 11, GPU-load operator
  to CPU 12, and observer to CPU 8/FIFO 90 by default. Configuration can override them.
- Sets `CUDA_DEVICE_MAX_CONNECTIONS=32` before controller CUDA initialization.
- Starts six normal-priority stress-ng `int64` workers on controller CPUs 8–13 in
  contended cases. It uses the existing shared CPU-load supervisor.
- Opens both transports, checks worker placement, reapplies IRQ placement after XSK
  binding, then opens the observer's start gate. No SSH polling occurs during timing.
- Verifies stress-worker identity, affinity and CPU-time progress immediately before
  and after measurement. Saves `stress-before.json`, `stress-after.json` and
  `stress-status.json`. A supervisor exit or failed check invalidates the case.
  Local SSH process status is monitored during measurement without remote polling.
- Collects the raw records, reports results and restores temporary settings on exit.

CPU progress uses the first field of `/proc/<pid>/task/<tid>/schedstat`:
cumulative thread execution time in integer nanoseconds. Each stress-ng CPU
worker runs in its main thread, so its PID and TID match. Every required worker
must retain its identity and placement and have a strictly positive runtime delta.
A zero delta fails; missing, inaccessible or malformed data, a replaced or exited
worker, and a decreasing counter invalidate the measurement. There is no fallback
to coarse accounting. The controller kernel must expose working per-task schedstat
runtime accounting. An unavailable or disabled counter cannot prove starvation.

Legacy `/proc` CPU ticks can remain unchanged for positive execution below one
10 ms tick on a 100 Hz accounting clock. For example, 224,000 ns is 0.224 ms and
passes the measurable-progress check even with zero tick progress. This does not
establish meaningful CPU utilization or adequate contention. Controller
near-starvation and contention adequacy require a separate investigation.

The snapshots retain legacy tick counters and add the accounting source, PID/TID,
runtime, sample time, run-queue wait and scheduling-event counters. The latter two
are diagnostics only. `stress-status.json` records per-worker runtime before and
after, delta in nanoseconds, milliseconds, seconds, validation result and reason.
CPU utilization uses that worker's monotonic sample interval, which includes the
existing start/stop boundary overhead; it is not precisely the packet window.
No minimum utilization threshold is imposed. Inspect the numeric runtime and
utilization fields even when the case passes.

The campaign saves `controller-preflight.json` and `observer-preflight.json`
before changing host settings. It stops when a required check fails or lacks
evidence. Each case saves effective CPU, link, IRQ and worker placement evidence
before the observer starts sending. The campaign copies the endpoint build
records under `build-records/` and saves build info, the executable SHA-256 and
key library identities in `*-build.json`. Each case records installed executable
hashes for both endpoints in `build-before.json` and `build-after.json`.
`*-executed.json` records the executable hash from Linux procfs at launch.
All three checks must match the recorded build for the case to pass.

Inspect `status.json` and `restoration.json` in the results directory and the
console log at `/path/to/campaign.log`. Use SIGINT or SIGTERM on the campaign
process to stop it. The runner verifies that remote workloads
have exited before it restores a host's settings. If shutdown cannot be
confirmed, `restoration.json` records the deferred restoration.
After confirming that all owned processes have exited, use the saved
`state_file` path from `campaign.json` to restore that endpoint.

```bash
sudo python3 /var/tmp/mixed-criticality/scripts/host.py restore --interface INTERFACE --state /var/tmp/mixed-criticality/campaign-TIMESTAMP.json
```

On prepared benchmark hosts, run this from the repository root to list the supported
early-stop and SSH-disconnect verification cases:

```bash
python3 applications/robot_control_benchmark_mixed_criticality/tests/hardware_faults.py --help
```

### Measurements and output

| Metric | Definition | Report |
| --- | --- | --- |
| External Hardware Sense-to-actuate RTT | Time from the observer transmitting a sensor-state packet to receiving the matching actuator command back from the controller, measured with the observer NIC’s hardware timestamps | p50, p99, p99.9, p99.99, max; mean/stddev in JSON |
| Real-time Primary Controller Latency | Time from the controller taking a sensor-state packet from its AF_XDP receive queue to immediately before it submits the matching actuator command for transmission, measured with controller software timestamps | Same percentiles |
| Target and GPU-load execution latency | Each operator's own callback end minus start | Mean and median |
| Delivery | First valid matching commands / successfully sent measured states | Percentage and returned, sent and scheduled counts |

#### Sample selection and output files

The two hardware timestamps use one observer NIC clock. No cross-host clock
subtraction or PTP synchronization is required for this RTT. Controller software
timestamps share one Holoscan clock. A GPU-load duration includes launches, stream
completion, its eight-element result check and publication.

Each run has 1,000 separate startup ticks. Primary distributions discard the first
and last 1,000 valid samples. Target/load distributions discard the first and last
100 own executions. The short 30-second run uses 10. For the standalone GPU baseline,
the runner caps the exclusions at one quarter of the nominal callback count per end.
Untrimmed raw records are retained. Displayed values use one decimal place. JSON retains precision.

The observer sends independently of replies. It does not retransmit. Missed send
slots are counted without catch-up bursts. The controller selects the newest state
when it has a backlog; replaced IDs remain visible. After sending stops, the observer
drains for 50 ms. Missing commands are reported separately from latency samples and
are not automatically labeled wire packet loss. Duplicate, reordered, invalid and
missing-hardware-timestamp counts remain separate.
The campaign fails validation if a measured reply lacks a hardware timestamp pair,
if the observer reports a failed transmit completion, or if a posted send still
lacks a completion after the drain.

**Standalone GPU-load comparison:** the baseline runs the GPU-load operator alone
in a Green Context with the configured load SM count (8 by default). It does not
reserve an idle IK partition or run CPU stress. Both its bar and the contended
GPU-load bars measure the full operator callback, including result checking and
publication. Older measurements of GPU launch through stream completion exclude
that work and are not directly comparable. Regenerate all bars from the same
implementation and retain the campaign configuration and execution plans.

Each case contains `observer.csv`, `controller.csv`, `target.csv`, `load.csv`,
`config.json`, `execution-plan.json`, placement/host readbacks, counters and logs.
`validation.json` records whether the checks passed and explains failures.
`RESULTS.txt` and the figures show validation status and retained sample counts.
Figures include the reason for each failed or unverified result and label any
plotted values from those runs as diagnostic only.
Delivery counts include all measured slots. They are reported separately from the
latency sample counts after timestamp pairing and trimming. A run without a
validation record appears as unverified.

The GPU baseline is under `load_baseline/`. Regenerate reports and figures with:

```bash
python3 applications/robot_control_benchmark_mixed_criticality/scripts/report.py /path/to/full-run/cpu_ik/alone
python3 applications/robot_control_benchmark_mixed_criticality/scripts/plot.py /path/to/full-run
```

Figures are written as PNG, SVG and PDF. Compare results only with their hardware,
software, placement, power and delivery records. A successful run does not guarantee
that a new platform matches a previously measured maximum latency.
