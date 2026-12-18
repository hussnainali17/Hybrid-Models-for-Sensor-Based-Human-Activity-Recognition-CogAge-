import re
from collections import defaultdict
from pathlib import Path
import numpy as np

SRC = Path("Sample")
OUT = Path("CogAge_data")
OUT.mkdir(exist_ok=True)

SENSOR_MAP = {
    "PhoneAccelerometer": "Accelerometer",
    "PhoneGyroscope": "Gyroscope",
    "PhoneGravity": "Gravity",
    "PhoneLinearAccelerometer": "LinearAcceleration",
    "PhoneMagnetometer": "Magnetometer",
    "android.sensor.accelerometer": "MSAccelerometer",
    "android.sensor.gyroscope": "MSGyroscope",
    "JinsAccelerometer": "JinsAccelerometer",
    "JinsGyroscope": "JinsGyroscope",
}

TARGET_T = {
    "Accelerometer": 400,
    "Gyroscope": 400,
    "Gravity": 400,
    "LinearAcceleration": 400,
    "Magnetometer": 400,
    "MSAccelerometer": 400,
    "MSGyroscope": 400,
    "JinsAccelerometer": 80,
    "JinsGyroscope": 80,
}

FOLDER_RE = re.compile(r"^(S\d+)_(\w+?)_([12])_extracted(_r)?$")


def load_sensor(path):
    a = np.loadtxt(path, delimiter=";", ndmin=2)
    t, inv = np.unique(a[:, 0], return_inverse=True)
    counts = np.bincount(inv)
    v = np.stack(
        [np.bincount(inv, weights=a[:, c]) / counts for c in range(1, min(4, a.shape[1]))],
        axis=1,
    )
    return t, v


def resample_sensor(t, v, n_steps):
    t0 = t[0]
    t_end = min(t[-1], t0 + 4000.0)
    grid = np.linspace(t0, t_end, n_steps)
    cols = [np.interp(grid, t, v[:, c]) for c in range(3)]
    return np.stack(cols, axis=1).astype(np.float32)


def main():
    folders = defaultdict(list)
    activities_set = set()
    for d in sorted(SRC.iterdir()):
        m = FOLDER_RE.match(d.name)
        if not (d.is_dir() and m) or m.group(4):
            continue
        subj, act, split, _ = m.groups()
        activities_set.add(act.lower())
        folders[split].append((subj, act.lower(), d))

    activities = sorted(activities_set)
    act_to_idx = {a: i for i, a in enumerate(activities)}
    print(f"Found {len(activities)} activities.")

    for split, prefix in [("1", "train"), ("2", "test")]:
        data_by_sensor = {name: [] for name in SENSOR_MAP.values()}
        labels = []
        skipped = 0
        for subj, act, d in sorted(folders[split], key=lambda f: (int(f[0][1:]), f[1])):
            events = sorted({int(p.stem.rsplit("_", 1)[1]) for p in d.glob("*_Event_*.data")})
            for ev in events:
                paths = {raw_s: d / f"{raw_s}_Event_{ev}.data" for raw_s in SENSOR_MAP}
                if not all(p.exists() and p.stat().st_size > 0 for p in paths.values()):
                    skipped += 1
                    continue
                try:
                    loaded = {}
                    for raw_s, out_s in SENSOR_MAP.items():
                        t, v = load_sensor(paths[raw_s])
                        if len(t) < 2 or v.shape[1] < 3:
                            raise ValueError("too short")
                        loaded[out_s] = resample_sensor(t, v, TARGET_T[out_s])
                    for out_s, arr in loaded.items():
                        data_by_sensor[out_s].append(arr)
                    labels.append(act_to_idx[act])
                except Exception:
                    skipped += 1
        y = np.array(labels, dtype=np.int64)
        np.save(OUT / f"{prefix}Labels.npy", y)
        for out_s, arr_list in data_by_sensor.items():
            arr = np.stack(arr_list, axis=0)
            np.save(OUT / f"{prefix}{out_s}.npy", arr)
        print(f"{prefix}: {len(y)} examples, skipped {skipped}, shape example Acc={data_by_sensor['Accelerometer'][0].shape}")


if __name__ == "__main__":
    main()
