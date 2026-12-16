# Benchmark tools

`cpu_contention_load.py` starts one normal-priority stress-ng `int64` worker per
requested CPU. It verifies CPU affinity, scheduling policy and worker progress,
then writes a readiness file after one second. On termination it stops its workers.
The robot-control and mixed-criticality benchmarks share this implementation.

Install the Ubuntu `stress-ng` package on the host that runs the workload.
