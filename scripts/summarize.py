"""Print results/gait.jsonl as a table. Usage: python summarize.py results/gait.jsonl"""

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/gait.jsonl"
rows = [json.loads(line) for line in open(path) if line.strip()]

cols = [
    ("tag", "tag", "{:<18}"),
    ("air_s", "mean_air_time_s", "{:>7.3f}"),
    ("contact_s", "mean_contact_time_s", "{:>10.3f}"),
    ("step_hz", "step_freq_hz_per_foot", "{:>8.2f}"),
    ("vx_mps", "mean_vx_mps", "{:>7.3f}"),
    ("torque", "mean_abs_torque_nm", "{:>7.2f}"),
    ("falls", "falls", "{:>6d}"),
    ("timeouts", "timeouts", "{:>9d}"),
]
print("".join(f"{h:<18}" if i == 0 else f"{h:>{len(fmt.format(0)) if 'd' in fmt else len(fmt.format(0.0))}}"
              for i, (h, _, fmt) in enumerate(cols)))
for r in rows:
    print("".join(fmt.format(r[k]) for _, k, fmt in cols))
