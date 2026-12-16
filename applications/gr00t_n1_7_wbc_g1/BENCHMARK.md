# Benchmark

This benchmark measures software latency and command timing when whole-body control (WBC)
and GR00T N1.7 run together on AGX Thor, comparing shared GPU execution with CUDA Green
Context isolation for WBC. Latency is measured from the source callback start to the command
sink callback end along two paths:

- **WBC (green):** joint state through the WBC inference operator to the combined joint
  command at 50 Hz.
- **GR00T image-to-command (teal):** image through the GR00T inference operator to its first
  trace-visible combined joint command, with 5 Hz inference selecting from 30 Hz mock images.

The diagrams highlight each measured path; dotted connections carry validation inputs.
Mock inputs and outputs exclude physical camera latency, robot communication, and actuator response.

```mermaid
flowchart LR
    subgraph w_path["WBC measurement"]
        direction TB
        w_State["Mock robot state<br/>50 Hz"]:::wbc
        w_Image["Mock images<br/>30 Hz"]:::op
        w_WBC["WBC"]:::wbc
        w_GR00T["GR00T N1.7<br/>5 Hz"]:::op
        w_Handler["Action handler"]:::wbc
        w_Combiner["Joint command<br/>combiner"]:::wbc
        w_Sink["Mock command sink"]:::wbc

        w_State -->|joint state| w_WBC
        w_State -->|IMU| w_WBC
        w_State -->|joint state| w_GR00T
        w_Image -->|image| w_GR00T
        w_WBC -->|control command| w_Handler
        w_GR00T -->|action chunk| w_Handler
        w_Handler -->|WBC command| w_Combiner
        w_Handler -->|upper-body overlay| w_Combiner
        w_Combiner -->|combined command| w_Sink
        w_Handler -.->|WBC validation| w_Sink
        w_Handler -.->|overlay validation| w_Sink
    end

    subgraph g_path["GR00T measurement"]
        direction TB
        g_State["Mock robot state<br/>50 Hz"]:::op
        g_Image["Mock images<br/>30 Hz"]:::gr00t
        g_WBC["WBC"]:::op
        g_GR00T["GR00T N1.7<br/>5 Hz"]:::gr00t
        g_Handler["Action handler"]:::gr00t
        g_Combiner["Joint command<br/>combiner"]:::gr00t
        g_Sink["Mock command sink"]:::gr00t

        g_State -->|joint state| g_WBC
        g_State -->|IMU| g_WBC
        g_State -->|joint state| g_GR00T
        g_Image -->|image| g_GR00T
        g_WBC -->|control command| g_Handler
        g_GR00T -->|action chunk| g_Handler
        g_Handler -->|WBC command| g_Combiner
        g_Handler -->|upper-body overlay| g_Combiner
        g_Combiner -->|combined command| g_Sink
        g_Handler -.->|WBC validation| g_Sink
        g_Handler -.->|overlay validation| g_Sink
    end

    classDef op fill:#E6E6E6,stroke:#666,color:#000
    classDef wbc fill:#76B900,stroke:#3F8500,color:#000
    classDef gr00t fill:#1DBBA4,stroke:#0D8473,color:#000
    linkStyle 0,4,6,8 stroke:#76B900,stroke-width:3px
    linkStyle 14,16,18,19 stroke:#1DBBA4,stroke-width:3px
```

## Results

<Accordion title="Jetson AGX Thor Benchmark Configuration">

- **Run date:** October 28–29, 2026 (UTC), one one-hour trial per Green Context condition on AGX Thor.
- **Platform:** NVIDIA Jetson AGX Thor Developer Kit; NVIDIA driver 595.78;
  PREEMPT_RT kernel `6.8.12-1021-rt-tegra`. The Jetson Linux package version was not recorded.
- **Isaac OS commit:** `3c3ca720ee5ecd6f47833e44489d7a461ada4030` (internal mirror).
- **Tools:** CUDA 13.2, TensorRT 10.16.0.72, Nsight Systems 2026.4.1.
- **Container image ID:** `sha256:14a7a8df08533ed3e1906b5fe53f564348484f3e32f25252b2b497f8c43606bc`.
- **Holoscan SDK:** prebuilt 5.0.0 from `nvcr.io/nvidia/clara-holoscan/holoscan:v5.0.0-cuda13`.
- **Configuration:** `config/control.yaml` and `operators/gr00t_n1_7/config/n1_7_g1.yaml`
  at the Isaac OS commit above; five GR00T model engines initialized before timed trials.
- **WBC SM allocation:** off: 0 (shared GPU); on: 2 of Thor's 20 SMs, leaving 18 for the residual graph.
- **Host settings:** reference 120W power mode (mode 1); CPU 2.601 GHz, GPU GPC 1.386 GHz,
  GPU NVD 1.557 GHz and EMC 4.266 GHz locked; display manager inactive; CPU deep idle disabled.
  The shared host preflight passed before and after each capture.
- **RT CPU budget:** `kernel.sched_rt_runtime_us=-1` (RT bandwidth throttling disabled).
  Timer migration was disabled with `kernel.timer_migration=0`.
- **Scheduling:** CPUs 8–13 isolated; default IRQ, unbound workqueue and kernel-thread
  affinity CPUs 0–7. Controller pinned to CPU 1, background operators to CPU 0,
  GR00T to CPU 12 (`SCHED_FIFO` priority 5), and WBC to CPU 13 (`SCHED_FIFO` priority 10).
  Worker affinity and scheduling were verified during each capture.
  Tickless operation and RCU offload were not enabled.
- **Measurement:** source callback start to sink callback end; a common 20-second warmup
  and 3,600-second source window for both paths. Each capture stops after 181,100 joint commands.
- **GR00T scope:** first trace-visible final command for each matched image. Retained action
  state and fan-in do not establish an image's contribution to later commands or action playback.
- **Measurement order:** one trial with Green Context off, then one with it on.
  All statistics describe the single trial for each condition.

</Accordion>

WBC p99.9 latency was **2.5747 ms with Green Context off** and
**0.3747 ms with Green Context on** while GR00T ran concurrently.
With Green Context on, WBC p50 was **0.2794 ms**; GR00T image-to-command
latency was **120.2659 ms at p50** and **140.2846 ms at p99.9**.
No measured response exceeded the 20 ms WBC or 200 ms GR00T latency budget.
Each condition was measured once for one hour.

GR00T commands are forwarded on the 50 Hz WBC update cycle. A result that misses
one update waits for the next, which can add about 20 ms to image-to-command latency.

The mock camera supplies images at 30 Hz; GR00T selects images at 5 Hz. The measured
GR00T operator span stays near 114–116 ms. The action handler forwards each result on a
50 Hz WBC tick (every 20 ms), so the wait after inference depends on when inference
finishes relative to that tick. This produces three observed end-to-end latency bands: about
120.25, 126.92, and 133.6 ms. The band change is in the handoff timing, not a comparable
change in GR00T operator time.

Results may fall in different latency bands. Report each run rather than only a pooled
mean. These bands were observed on core-isolated machines running both supported
operating systems: Ubuntu and Yocto.
In these captures, Green Context reduced WBC tail latency. GR00T image-to-command
latency had a lower median but a higher p99.9. These measurements do not establish
the cause of differences between machines.

| Run | Responses | Avg (ms) | P50 (ms) | P99.9 (ms) | Max (ms) | StdDev (ms) | Budget exceedances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| run01 | 4500 | 126.9122 | 126.9152 | 126.9325 | 126.9517 | 0.1175 | 0 |
| run02 | 4500 | 120.2451 | 120.2466 | 120.2691 | 120.2904 | 0.0320 | 0 |
| run03 | 4500 | 126.9110 | 126.9133 | 126.9333 | 126.9627 | 0.0655 | 0 |
| run04 | 4500 | 126.9180 | 126.9213 | 126.9592 | 126.9890 | 0.0835 | 0 |
| run05 | 4500 | 120.2511 | 120.2541 | 120.2684 | 120.2711 | 0.0641 | 0 |
| run06 | 4500 | 133.5844 | 133.5875 | 133.6009 | 133.6357 | 0.0774 | 0 |
| run07 | 4499 | 120.2505 | 120.2533 | 120.2718 | 120.3405 | 0.0700 | 0 |
| run08 | 4500 | 120.2494 | 120.2537 | 120.2953 | 120.3135 | 0.0853 | 0 |
| run09 | 4500 | 133.5888 | 133.5906 | 133.6034 | 133.6586 | 0.0522 | 0 |

### WBC results

| Metric | Green Context off | Green Context on |
| --- | ---: | ---: |
| Measured samples | 180,001 | 180,001 |
| Latency p50 | 0.2560 ms | 0.2794 ms |
| Latency p99.9 | 2.5747 ms | 0.3747 ms |
| Sink completion rate | 50.0 Hz | 50.0 Hz |
| Responses over 20 ms | 0 | 0 |

### GR00T image-to-command results

| Metric | Green Context off | Green Context on |
| --- | ---: | ---: |
| Measured samples | 18,000 | 18,000 |
| Latency p50 | 126.9310 ms | 120.2659 ms |
| Latency p99.9 | 126.9618 ms | 140.2846 ms |
| Sink completion rate | 5.0 Hz | 5.0 Hz |
| Responses over 200 ms | 0 | 0 |

<Accordion title="Full Results">

All statistics describe one one-hour trial per condition. Green Context off was
measured first, followed by Green Context on; there are no repeated trials.

### WBC statistics

| Metric | Green Context off | Green Context on |
| --- | ---: | ---: |
| Latency mean | 0.2487 ms | 0.2560 ms |
| Latency minimum | 0.0978 ms | 0.1001 ms |
| Latency p50 | 0.2560 ms | 0.2794 ms |
| Latency p90 | 0.3121 ms | 0.3107 ms |
| Latency p99 | 0.5163 ms | 0.3197 ms |
| Latency p99.9 | 2.5747 ms | 0.3747 ms |
| Latency maximum | 6.4768 ms | 0.5130 ms |
| Latency standard deviation | 0.1497 ms | 0.0506 ms |
| Sink period error p99.9 | 3.0039 ms | 0.2292 ms |
| Source callback rate | 50.0000 Hz | 50.0000 Hz |
| Emit rate | 50.0000 Hz | 50.0000 Hz |
| Sink completion rate | 50.0000 Hz | 50.0000 Hz |

### GR00T image-to-command statistics

| Metric | Green Context off | Green Context on |
| --- | ---: | ---: |
| Latency mean | 126.9216 ms | 120.9890 ms |
| Latency minimum | 123.6629 ms | 116.9553 ms |
| Latency p50 | 126.9310 ms | 120.2659 ms |
| Latency p90 | 126.9468 ms | 120.2834 ms |
| Latency p99 | 126.9553 ms | 140.2681 ms |
| Latency p99.9 | 126.9618 ms | 140.2846 ms |
| Latency maximum | 146.9024 ms | 140.2948 ms |
| Latency standard deviation | 0.2215 ms | 3.7314 ms |
| Sink period error p99.9 | 0.1321 ms | 20.0133 ms |
| Source callback rate | 30.0000 Hz | 30.0000 Hz |
| Emit rate | 30.0000 Hz | 30.0000 Hz |
| Sink completion rate | 5.0000 Hz | 5.0000 Hz |

Each trial uses the same one-hour source window after a 20-second warmup. Eligible
images arrive at 30 Hz, while GR00T selects images for inference at 5 Hz. Unmatched
images have no trace-visible response on this exact path; they do not prove a transport drop.
Matched / selected counts refer to first responses. Counts are not pooled across paths.

| Path / condition | Trial | Eligible | Matched / selected | Unmatched | p50 (ms) | p99.9 (ms) | Max (ms) | Over budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WBC off | 1 | 180,001 | 180,001 | 0 | 0.2560 | 2.5747 | 6.4768 | 0 |
| WBC on | 1 | 180,001 | 180,001 | 0 | 0.2794 | 0.3747 | 0.5130 | 0 |
| GR00T off | 1 | 108,001 | 18,000 | 90,001 | 126.9310 | 126.9618 | 146.9024 | 0 |
| GR00T on | 1 | 108,001 | 18,000 | 90,001 | 120.2659 | 140.2846 | 140.2948 | 0 |

</Accordion>

## Run the benchmark

The following sections use the application container. For the prebuilt Isaac OS
Yocto image, follow [Run on Yocto](#run-on-yocto).

<Info>
Before benchmarking, check your AGX Thor host for settings that may limit performance.
Run this command on the host from the repository root:

```bash
python3 tools/host_preflight.py
```

Follow [Optimize your host](../../docs/how-to/optimize_your_host.mdx#check-your-configuration)
for setup guidance. Use the host settings above to reproduce these results.
</Info>

See [Profile an Application](../../docs/how-to/profile_an_application.mdx)
for profiling and report options.

### Build and capture

Set `WBC_SMS=2` for Green Context on, or `0` for off. The unprofiled 500-command run
initializes the models before capture. Verify the SM allocation in the application log.

```bash
./isaac_os build gr00t_n1_7_wbc_g1

WBC_SMS=2
TRIAL=1
OUT="build/benchmarks/gr00t/thor/wbc-sms-$WBC_SMS/trial-$TRIAL"
mkdir -p "$OUT"

./isaac_os run gr00t_n1_7_wbc_g1 mock --no-local-build --no-docker-build \
  -- --benchmark-controller-core=1 --benchmark-background-core=0 \
  --benchmark-gr00t-core=12 --benchmark-wbc-core=13 \
  --green-context-wbc-sms="$WBC_SMS" --message-count=500 > "$OUT/readiness.log" 2>&1

./isaac_os run gr00t_n1_7_wbc_g1 mock --no-local-build --no-docker-build \
  --nsys-args="--trace=nvtx --sample=none --backtrace=none --cpuctxsw=none --force-overwrite=true -o /workspace/isaac_os/$OUT/profile" \
  -- --benchmark-controller-core=1 --benchmark-background-core=0 \
  --benchmark-gr00t-core=12 --benchmark-wbc-core=13 \
  --green-context-wbc-sms="$WBC_SMS" --message-count=181100 > "$OUT/application.log" 2>&1
```

The 181,100 final joint commands allow a 20-second warmup, one-hour measurement window
and about 2 seconds for trailing responses at 50 Hz. Run once with Green Context off
and once with it on, using the same build and host settings. Keep a separate output
directory for each condition; no repeated trials are needed.

### Analyze

From the same host shell, open the capture directory in the app container:

```bash
./isaac_os run-container gr00t_n1_7_wbc_g1 mock --no-docker-build -- \
  "cd /workspace/isaac_os/$OUT && exec bash"
```

Run all remaining commands in this container shell: export the capture, then generate
the WBC and GR00T reports below.

```bash
nsys export --type sqlite --include-blobs=true --force-overwrite=true \
  -o profile.sqlite profile.nsys-rep
```

#### WBC path

Select the joint-state-to-command path with a 20 ms period and latency budget:

```bash
cat > wbc-path.txt <<'EOF'
mock_joint_state_source.out_wbc_joint_state -> agile_wbc.in_joint_state -> agile_wbc.out_joint_command -> gr00t_action_handler.in_control_command -> gr00t_action_handler.out_control_command -> joint_command_combiner.in_primary_joint_command -> joint_command_combiner.out_joint_command -> mock_joint_command_sink.in_joint_command
EOF

nsys stats --report-dir /workspace/isaac_os/tools/profiling \
  --report 'data_flow_tracking:port-path-file=wbc-path.txt:responses=first:window-unit=ns:warmup=20000000000:window=3600000000000:expected-period-ns=20000000:latency-budget-ns=20000000' \
  --format json --timeunit msec --force-overwrite=true --output wbc \
  profile.sqlite 2> wbc-report.stderr
```

#### GR00T image-to-command path

Select the image-to-first-command path with a 200 ms period and latency budget:

```bash
cat > image-path.txt <<'EOF'
mock_image_source.out_image -> gr00t_n1_7.in_image -> gr00t_n1_7.out_action_chunk -> gr00t_action_handler.in_action_chunk -> gr00t_action_handler.out_action_command -> joint_command_combiner.in_overlay_joint_command -> joint_command_combiner.out_joint_command -> mock_joint_command_sink.in_joint_command
EOF

nsys stats --report-dir /workspace/isaac_os/tools/profiling \
  --report 'data_flow_tracking:port-path-file=image-path.txt:responses=first:window-unit=ns:warmup=20000000000:window=3600000000000:expected-period-ns=200000000:latency-budget-ns=200000000' \
  --format json --timeunit msec --force-overwrite=true --output image \
  profile.sqlite 2> image-report.stderr
```

Expect about 180,000 matched WBC messages and 18,000 matched images in each one-hour
window. About 108,000 images are eligible at 30 Hz; unmatched images have no visible
response on this exact path because inference selects images at 5 Hz.

### Run on Yocto

Verify the image with [Prepare the target for benchmarks](../../docs/tutorials/yocto_agx_thor_demo.mdx#prepare-the-target-for-benchmarks)
after boot. The image applies OS tuning at startup. The runner checks those
settings before every run; it does not change them.

Run as root on AGX Thor. The image must include the mock executable, the
[Yocto runner](../../tools/benchmarks/yocto_benchmark.py), and Nsight Systems
2026.3.1. The runner is included in `isaac-os-ptest`.

```bash
BENCH=/usr/lib/isaac-os/ptest/source/tools/benchmarks/yocto_benchmark.py
python3 "$BENCH" run gr00t-wbc
```

The default is a 20-second warmup, a 900-second measurement window, and a
two-second response margin at 50 Hz: 46,100 final joint commands. WBC uses CPU 13
and two GPU SMs through a Green Context; GR00T uses CPU 12. Controller and
background work use CPUs 1 and 0. This 15-minute measurement is separate from
the one-hour container campaigns above.

An unprofiled 500-command readiness run builds or loads the model engines first.
First-use engine creation can take much longer than those commands; readiness
has a one-hour failure timeout. The timed capture has a separate deadline.

Expected terminal output, with a different result-directory suffix for each run:

```text
Results: /data/test-results/isaac-os-gr00t-wbc.<suffix>
Checking host settings.
Running readiness checks.
Readiness passed.
Measuring for 900 seconds after warmup.
Capture completed.
Workstation analysis is required before this capture can pass validation.
```

Exit status `0` at this stage means capture completed, not that latency validation
passed. In `status.json`, the state is `captured`, capture status is `0`, and
validation status is `null`. The target may produce `profile.qdstrm` without
`profile.nsys-rep`; the workstation step imports that raw stream.

`--seconds` changes the measurement duration. `--results-root` selects persistent
storage; the default is `/data/test-results`. Each invocation creates a unique
directory. `--nsys-root` overrides the target installation root, whose default is
`/opt/nvidia/nsight-systems/2026.3.1`.

The runner retains `run.json`, `status.json`, `provenance.json`, readiness and
application logs, Nsight version, configuration and executable identity,
before/after system evidence, hardware monitoring, and a matching analysis-tool
bundle. It stops its own processes and monitor after completion, failure,
timeout, or interruption. Retain failed directories; `status.json` names the
failed stage. Timeouts return `124`; interruption returns `130` or `143`.

#### Copy results to the build host

Use the exact target path printed by the run and the absolute `HOST_RESULT_DIR`
printed during the image build:

```bash
GR00T_REMOTE_DIR=/data/test-results/isaac-os-gr00t-wbc.REPLACE_WITH_PRINTED_SUFFIX
HOST_RESULT_DIR=/absolute/path/to/tegra-demo-distro/yocto-results
mkdir -p "$HOST_RESULT_DIR"
scp -r "root@192.168.55.1:$GR00T_REMOTE_DIR" "$HOST_RESULT_DIR/"
GR00T_TEST_DIR="$HOST_RESULT_DIR/${GR00T_REMOTE_DIR##*/}"
```

#### Analyze on the build host

Use native x86-64 Ubuntu with the Nsight Systems CLI and importer matching the
recorded target version. See [Profile an Application](../../docs/how-to/profile_an_application.mdx)
for reporting concepts. The runner uses the retained data-flow report script,
measurement window, and exact port paths instead of tools from a newer checkout.

<Accordion title="Install the matching workstation analysis tools">

On native x86-64 Ubuntu:

```bash
GR00T_TOOLS_DIR="$HOST_RESULT_DIR/.cache/gr00t-nsight"
mkdir -p "$GR00T_TOOLS_DIR"
sudo apt-get update
sudo apt-get install -y curl python3 openssh-client
curl -fL -o "$GR00T_TOOLS_DIR/nsight-systems-cli.deb" \
  https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_3/NsightSystems-linux-cli-public-2026.3.1.157-3804839.deb
sudo apt-get install -y "$GR00T_TOOLS_DIR/nsight-systems-cli.deb"
/opt/nvidia/nsight-systems-cli/2026.3.1/target-linux-x64/nsys --version
/opt/nvidia/nsight-systems-cli/2026.3.1/host-linux-x64/QdstrmImporter --version
```

</Accordion>

```bash
python3 "$GR00T_TEST_DIR/analysis-tools/yocto_benchmark.py" analyze gr00t-wbc --results-dir "$GR00T_TEST_DIR"
```

The workstation installation root defaults to
`/opt/nvidia/nsight-systems-cli/2026.3.1`. Use `--nsys-root` if it is installed
elsewhere. The analyzer rejects a tool-version mismatch.

Example output for the default 900-second window. Latency values vary by run:

```text
Path   Responses     Hz   Avg (ms)   P50 (ms)  P99.9 (ms)   Max (ms) Budget (ms) Exceedances
WBC        45000   50.0     0.2423     0.2719      0.3166     0.3660          20           0
GR00T       4500    5.0   120.2451   120.2487    120.2684   120.2881         200           0
WBC and GR00T validation passed.
Results: /absolute/path/to/tegra-demo-distro/yocto-results/isaac-os-gr00t-wbc.<suffix>
```

Exit status `0` and state `passed` in `status.json` mean both reports passed.
The analyzer checks capture duration, complete CSV rows, exact port paths,
response counts, source-count consistency, completion rates, finite latency metrics, and zero
budget exceedances. The budgets are 20 ms for WBC and 200 ms for GR00T. Trace-health
warnings, partial captures, missing results, or budget exceedances fail validation.
WBC allows one response above or below the expected count at the measurement
window boundary (44,999–45,001 for 900 seconds). Matched sources, sink completions,
and selected responses must still agree with the measured response count. The
full capture coverage, 50 Hz rate, and 20 ms deadline checks still apply.

The image source runs at 30 Hz while inference selects images at 5 Hz. Unmatched
GR00T source images are expected and are not treated as transport loss. Source
counts do not have to equal exactly 30 times the window duration; measurement
boundaries can change those counts. These mock paths do not measure physical
robot response.

Keep `validation.json`, both summary CSVs, report stderr, the raw capture,
matching helpers, and all logs with the image provenance. Copy evidence before
reflashing. No manual OS restoration is needed after a normal run.
