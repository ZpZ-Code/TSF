"""Pre-registered Round-02 events (rule in tsf/faults.sample_events_r2). Uses only split
lengths, never test values. Writes results/events.csv."""
import os

import pandas as pd

from common import CFG, H, L, RES_DIR, origins, stream
from tsf.faults import sample_events_r2

mf = CFG["main_fault"]
rows = []
for ds in ["ETTh1", "Weather"]:
    st = stream(ds)
    O = origins(ds, "test")
    M = mf["drain_margin_mult_H"][ds] * H
    D = mf["duration_mult_H"] * H
    evs = sample_events_r2(mf["n_events"], mf["event_base_seed"][ds], st.z.shape[1], O[0], O[-1], L, H, D, M,
                           mf["magnitude"], mf["operator"])
    tags = [("main_bias0.5_D4H", mf["magnitude"])]
    if CFG["sensitivity_fault"]["dataset"] == ds:
        tags.append((CFG["sensitivity_fault"]["tag"], CFG["sensitivity_fault"]["magnitude"]))
    for tag, mag in tags:
        for ev in evs:
            d = ev.to_dict()
            d["magnitude"] = mag
            d.update(dataset=ds, fault_tag=tag, channel_name=st.columns[ev.channel],
                     train_std_raw=float(st.std[ev.channel]), raw_offset=float(ev.sign * mag * st.std[ev.channel]),
                     nominal_drain=ev.end + L + H, drain_margin=M, first_test_origin=O[0], last_test_origin=O[-1],
                     post_nominal_end=ev.end + L + H + 4 * H - 1)
            rows.append(d)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES_DIR, "events.csv"), index=False)
print(df.to_string())
