import csv
import sys
import statistics as st
from pathlib import Path
from collections import Counter

def num(value):
    try:
        return float(value.strip().split()[0])
    except (ValueError, AttributeError, IndexError):
        return None

for arg in sys.argv[1:]:
    folder = Path(arg)

    print(f"\n===== {folder} =====")

    for path in sorted(folder.glob("*.csv")):

        with path.open() as f:
            rows = [
                {k.strip(): num(v) for k, v in r.items()}
                for r in csv.DictReader(f)
            ]

        active = [
            r for r in rows
            if (r.get("utilization.gpu [%]") or 0) >= 90
        ]

        print(f"\n--- {path.stem} ---")
        print("Total samples:", len(rows))
        print("Active samples:", len(active))

        for key in [
            "temperature.gpu",
            "power.draw [W]",
            "enforced.power.limit [W]",
            "clocks.current.sm [MHz]",
            "clocks.current.memory [MHz]",
            "utilization.gpu [%]",
        ]:
            vals = [
                r[key] for r in active
                if r.get(key) is not None
            ]

            if vals:
                print(
                    f"{key}: min={min(vals):.2f}, "
                    f"median={st.median(vals):.2f}, "
                    f"max={max(vals):.2f}"
                )

        limits = Counter(
            r.get("enforced.power.limit [W]")
            for r in active
        )

        print("Enforced limits:", dict(limits))

        valid = bool(active) and all(
            x is not None and 79.9 <= x <= 80.1
            for x in limits
        )

        print("POWER GATE:",
              "PASS" if valid else "REVIEW REQUIRED")

        if len(active) < 20:
            print("WARNING: Limited telemetry coverage")

        result = path.with_suffix(".txt")

        if result.exists():
            for line in result.read_text().splitlines():
                if line.startswith("RESULT "):
                    print(line)

