import csv
import os
import pathlib
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime

precision = sys.argv[1]
assert precision in ("fp16", "bf16")

def read(path):
    return pathlib.Path(path).read_text().strip()

def optional(path):
    try:
        return int(read(path))
    except (OSError, ValueError):
        return None

sensors = []

for hw in pathlib.Path("/sys/class/hwmon").glob("hwmon*"):
    if not (hw / "name").exists():
        continue

    if read(hw / "name") != "coretemp":
        continue

    for label in hw.glob("temp*_label"):
        if read(label) == "Package id 0":
            sensors.append(
                label.with_name(
                    label.name.replace("_label", "_input")
                )
            )

assert sensors, "STOP: CPU temperature sensor unavailable"

sensor = sensors[0]

def temperature():
    return int(read(sensor)) / 1000

assert temperature() < 75, \
    "STOP: CPU needs cooldown before starting"

folder = pathlib.Path("reports") / (
    f"ai-monitor-b4s512-{precision}-" +
    datetime.now().strftime("%Y%m%d-%H%M%S")
)

folder.mkdir(parents=True)

freqs = list(
    pathlib.Path("/sys/devices/system/cpu").glob(
        "cpu[0-9]*/cpufreq/scaling_cur_freq"
    )
)

throttle = pathlib.Path(
    "/sys/devices/system/cpu/cpu0/"
    "thermal_throttle/package_throttle_count"
)

print("CPU initial temperature:", temperature())
print("Initial throttle counter:", optional(throttle))
print("Monitor reports:", folder)

process = subprocess.Popen(
    [
        sys.executable, "-u",
        "benchmarks/real_ai_b4s512.py",
        precision
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    start_new_session=True
)

def capture():
    with (folder / "training-output.txt").open("w") as f:
        for line in process.stdout:
            entry = (
                datetime.now().isoformat(
                    timespec="milliseconds"
                ) + " | " + line
            )
            f.write(entry)
            f.flush()
            print(line, end="", flush=True)

reader = threading.Thread(
    target=capture, daemon=False
)
reader.start()

def stop_child():
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)

        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

peak = temperature()
reason = "COMPLETED"

try:
    with (folder / "cpu-telemetry.csv").open("w") as f:
        writer = csv.writer(f)

        writer.writerow([
            "timestamp",
            "cpu_package_c",
            "cpu_frequency_median_mhz",
            "package_throttle_count"
        ])

        while process.poll() is None:
            temp = temperature()
            peak = max(peak, temp)

            values = [
                v for p in freqs
                if (v := optional(p)) is not None
            ]

            writer.writerow([
                datetime.now().isoformat(
                    timespec="milliseconds"
                ),
                temp,
                statistics.median(values) / 1000
                if values else "",
                optional(throttle)
            ])

            f.flush()

            if temp >= 90:
                reason = "CPU_THERMAL_STOP"
                print("\nSTOP: CPU reached", temp, "C")
                stop_child()
                break

            time.sleep(0.25)

except KeyboardInterrupt:
    reason = "USER_STOP"
    stop_child()

finally:
    stop_child()
    reader.join()
    process.stdout.close()

    print("\n===== MONITOR SUMMARY =====")
    print("Status:", reason)
    print("Peak sampled CPU temperature:", peak)
    print("Final throttle counter:", optional(throttle))
    print("Benchmark exit code:", process.returncode)
    print("Reports:", folder)

sys.exit(
    0 if reason == "COMPLETED"
    and process.returncode == 0 else 1
)
