"""Recompute loss scores from published scalar measurements and frozen parameters."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scaling import excess_prediction, loss_score
from forecast import summarize, rank_configurations

ROOT = Path(__file__).resolve().parents[1]

def main():
    metadata = {s["surface"]: s for s in json.loads((ROOT/"data/measurements.json").read_text())}
    fits = json.loads((ROOT/"data/frozen_fits.json").read_text())
    groups = defaultdict(list)
    with (ROOT/"data/loss_measurements.csv").open() as stream:
        for row in csv.DictReader(stream):
            meta = metadata[row["surface"]]
            if meta["included_in_primary"] and row["selector"] == "snapkv":
                groups[(row["surface"],int(row["slots"]),int(row["bits"]))].append(row)
    result = {}
    for metric,field in [("delta","delta_nll"),("kl","kl_nats")]:
        result[metric] = {}
        for family in ("qwen","llama"):
            points=[];targets=[]
            for (name,slots,bits),rows in sorted(groups.items()):
                is_qwen="Qwen" in metadata[name]["checkpoint"]
                if is_qwen != (family=="qwen"):
                    continue
                meta=metadata[name]
                points.append([meta["n_params_billions"],slots,bits,meta["length"]])
                targets.append(sum(float(r[field]) for r in rows)/len(rows))
            parameters=[fits[metric][family]["in_grid"][k] for k in ("C","alpha_M","gamma_N","Q","alpha_b","delta_N")]
            result[metric][family]=loss_score(np.array(targets),excess_prediction(np.array(points),parameters))
    frozen=json.loads((ROOT/"data/frozen32b.json").read_text())
    result["frozen32b"]={}
    points=frozen["points"];observed=np.array([p["observed"] for p in points])
    for key in ("uncoupled","width_aware"):
        predicted=np.array([p[key] for p in points])
        result["frozen32b"][key]=loss_score(observed,predicted)|{"mre_pct":float(100*np.mean(np.abs(predicted-observed)/observed))}
    reference = next(s for s in json.loads((ROOT/"data/extended_surfaces.json").read_text()) if s["job"] == "v2_q14b_8k")
    result["frozen32b_components"] = summarize(frozen, reference)["scores"]
    components = json.loads((ROOT/"data/forecast_components.json").read_text())
    result["frozen32b_allocation"] = rank_configurations(components["allocation"]["candidates"])["scores"]
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
