"""Round-03 pre-registered events (rules in tsf/faults.py; only split lengths are used, never values).
  ETTh1, WeatherClean : design 'block'  -> as many non-overlapping event blocks as fit (sample_blocks_r3);
  ETTh1 (control)     : design 'nested_r2' -> the six Round-02 ETTh1 events (overlapping windows; one cluster);
  SynVAR-drift-gXXX   : design 'block' (as many as fit) + design 'nested' (3 events, Round-02 rule, overlapping)
Independent unit: one block of a real dataset, or one synthetic series. Writes results/events_r3.csv."""
import os

import pandas as pd

from common import CFG, H, L, RES_DIR, origins, stream
from tsf.faults import block_span, sample_blocks_r3, sample_events_r2

F = CFG["fault"]
D = F["duration_mult_H"] * H
rows = []


def add(ds, ev, design, unit, M, eid):
    st = stream(ds)
    O = origins(ds, "test")
    before, after = block_span(L, H, D, M)
    d = ev.to_dict()
    d.update(event_id=eid, dataset=ds, family="SynVAR" if ds.startswith("SynVAR") else ds, design=design, unit=unit,
             fault_tag=F["tag"], channel_name=st.columns[ev.channel], train_std_raw=float(st.std[ev.channel]),
             raw_offset=float(ev.sign * ev.magnitude * st.std[ev.channel]), drain_margin=M,
             nominal_drain=ev.end + L + H, span_first_origin=ev.start - before, span_last_origin=ev.start + after,
             data_row_lo=ev.start - before - L + 1, data_row_hi=ev.start + after + H,
             first_test_origin=O[0], last_test_origin=O[-1], n_test_origins=len(O))
    rows.append(d)


blocks_info = []
for ds in ["ETTh1", "WeatherClean"]:
    c = CFG["datasets"][ds]
    st = stream(ds)
    O = origins(ds, "test")
    M = c["drain_margin_mult_H"] * H
    evs, n, span = sample_blocks_r3(c["event_base_seed"], st.z.shape[1], O[0], O[-1], L, H, D, M, F["magnitude"], F["operator"])
    blocks_info.append(dict(dataset=ds, n_test_origins=len(O), block_span=span, gap=L + H, n_blocks=n, M=M))
    for ev in evs:
        add(ds, ev, "block", f"{ds}-b{ev.event_id}", M, ev.event_id)
# ETTh1 Round-02 events as a nested (correlated) secondary set
r2 = pd.read_csv(os.path.join(os.path.dirname(RES_DIR), "..", "26121102_动机深化验证", "results", "events.csv"))
r2 = r2[(r2.dataset == "ETTh1") & (r2.fault_tag == "main_bias0.5_D4H")]
from tsf.faults import Event  # noqa: E402
for r in r2.itertuples():
    ev = Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign), float(r.magnitude), r.operator)
    add("ETTh1", ev, "nested_r2", "ETTh1-nestedR2", int(r.drain_margin), 100 + int(r.event_id))
sv = CFG["datasets"]["SynVAR"]
for g in sv["data_seeds"]:
    ds = f"SynVAR-drift-g{g}"
    st = stream(ds)
    O = origins(ds, "test")
    M = sv["drain_margin_mult_H"] * H
    base = sv["event_base_seed_offset"] + 10 * g
    evs, n, span = sample_blocks_r3(base, st.z.shape[1], O[0], O[-1], L, H, D, M, F["magnitude"], F["operator"])
    blocks_info.append(dict(dataset=ds, n_test_origins=len(O), block_span=span, gap=L + H, n_blocks=n, M=M))
    for ev in evs:
        add(ds, ev, "block", f"g{g}", M, ev.event_id)
    nest = sample_events_r2(sv["events_per_series"], base + 5, st.z.shape[1], O[0], O[-1], L, H, D, M, F["magnitude"], F["operator"])
    for ev in nest:
        add(ds, ev, "nested", f"g{g}", M, 100 + ev.event_id)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES_DIR, "events_r3.csv"), index=False)
pd.DataFrame(blocks_info).to_csv(os.path.join(RES_DIR, "B_block_capacity.csv"), index=False)
print(pd.DataFrame(blocks_info).to_string())
print(df[["dataset", "design", "unit", "event_id", "channel_name", "start", "end", "sign", "raw_offset", "span_first_origin", "span_last_origin"]].to_string())
