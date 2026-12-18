import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.process_tree.utils.generic import parse
from scipy import stats

CSV = sys.argv[1] if len(sys.argv) > 1 else "dataset_for_exam.csv"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
OUT.mkdir(parents=True, exist_ok=True)

CASE, ACT, TS = "stay_id", "activity", "time"
C, A, T = "case:concept:name", "concept:name", "time:timestamp"  # standard pm4py names
ENTER, TRIAGE = "Enter the ED", "Triage in the ED"
VITAL, RECON = "Vital sign check", "Medicine reconciliation"
DISP, EXIT = "Medicine dispensations", "Discharge from the ED"
RES = {}  # dictionary where every result of the report is stored

 # Save a dataframe and keep it in RES
def table(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    RES[name] = df.to_dict("records")

# Finish and save the current matplotlib figure
def figure(name):
    plt.tight_layout() # ajust the margin
    plt.savefig(OUT / f"{name}.png", dpi=180)
    plt.close()


# Data preprocessing 
raw = pd.read_csv(CSV, low_memory=False) # low_memory=False avoids warnings
df = raw.copy()
df[TS] = pd.to_datetime(df[TS], errors="coerce") # convert the time column to real dates (bad values become NaT)
df = df.dropna(subset=[CASE, ACT, TS]).drop_duplicates() 
audit = {"raw_rows": len(raw), "rows_after_exact_duplicates": len(df), # number of rows before and after
         "stays": int(df[CASE].nunique())}

# Temperatures convertion from celsius to fahrenheit
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
celsius = df["temperature"].between(30, 45)
df.loc[celsius, "temperature"] = df.loc[celsius, "temperature"] * 9 / 5 + 32
audit["temperatures_converted_C_to_F"] = int(celsius.sum()) #  # number of values converted

# Plausibility bounds
BOUNDS = {"temperature": (90, 110), "heartrate": (20, 250), "resprate": (4, 60),
          "o2sat": (50, 100), "sbp": (50, 280), "dbp": (20, 180)}
noise = [] # per variable
for col, (low, high) in BOUNDS.items():
    values = pd.to_numeric(df[col], errors="coerce")  # convert the column to numbers
    bad = values.notna() & ~values.between(low, high)
    noise.append({"variable": col, "min_plausible": low, "max_plausible": high,
                  "rejected_values": int(bad.sum())})
    df[col] = values.mask(bad) # replace impossible values by NaN
pain_text = df["pain"].astype("string").str.strip() #pain mix text and number -> str
pain_num = pain_text.str.replace(r"^(\d+)\s*/\s*10$", r"\1", regex=True) # 1/10 to 1 
bounds_ = pain_num.str.extract(r"^(\d+)\s*-\s*(\d+)$").astype(float) # 1-2 to 1.5
pain = pd.to_numeric(pain_num, errors="coerce").fillna(bounds_.mean(axis=1, skipna=False)) # text missing values
pain = pain.where(pain.between(0, 10)) # keep only values between 0 and 10
noise.append({"variable": "pain", "min_plausible": 0, "max_plausible": 10,
              "rejected_values": int((pain_text.notna() & pain.isna()).sum())}) # text that could not be converted
df["pain"] = pain
table(pd.DataFrame(noise), "noise")

# One activity execution is (stay_id, activity, timestamp)
df = df.sort_values([CASE, TS], kind="stable") # keeps the detail (diagnoses, drugs)
log = df.drop_duplicates([CASE, ACT, TS]).copy() # used for the process analysis
audit["process_events"] = len(log) # number of events once the duplicated rows are removed
rows_per_act = pd.DataFrame({"rows": df[ACT].value_counts(),
                             "events": log[ACT].value_counts()})
table(rows_per_act.rename_axis("activity").reset_index(), "deduplication")

#  Variant is the ordered list of activities of one stay
def variants(frame, merge_repeats=False):
    seq = frame.groupby(CASE, sort=False)[ACT].agg(tuple)
    if merge_repeats:
        # keep an activity only if it differs from the previous one
        seq = seq.map(lambda s: tuple(a for i, a in enumerate(s) if i == 0 or a != s[i - 1]))
    return seq


audit["variants_before_deduplication"] = int(variants(df).nunique())
audit["variants_after_deduplication"] = int(variants(log).nunique())
audit["variants_repeats_merged"] = int(variants(log, True).nunique())

# Case table
times = log.groupby(CASE)[TS].agg(["min", "max"]) # first and last event time of each stay
cases = pd.DataFrame({"duration_h": (times["max"] - times["min"]).dt.total_seconds() / 3600}) # first and last event time of each stay
cases["n_events"] = log.groupby(CASE).size()
for col in ["gender", "race", "arrival_transport", "disposition", "acuity"]: # attributes constant during a stay
    cases[col] = df.groupby(CASE)[col].first() # take the first non-missing value of the stay
triage = df[df[ACT] == TRIAGE].groupby(CASE)[list(BOUNDS) + ["pain"]].first()  # vital signs measured at triage
cases = cases.join(triage)
audit["stays_without_discharge"] = int((~cases.index.isin(log.loc[log[ACT] == EXIT, CASE])).sum())
audit["stays_zero_or_negative_duration"] = int((cases["duration_h"] <= 0).sum())
missing = cases[["acuity", "disposition", "arrival_transport"] + list(BOUNDS) + ["pain"]].isna().mean() # share of missing values per variable
table((missing * 100).round(1).rename_axis("variable").reset_index(name="missing_pct"), "missing_per_case") # percentage
RES["audit"] = audit
cases.reset_index().to_csv(OUT / "cases.csv", index=False)

# Metrics
los = cases["duration_h"]
rng = np.random.default_rng(2)
boot = np.median(rng.choice(los.to_numpy(), size=(5000, len(los))), axis=1) # 5000 resamples with replacement
RES["duration"] = {"n": len(los), "mean": los.mean(), "median": los.median(),
                   "p90": los.quantile(.9), "max": los.max(),
                   "ci95_median": np.percentile(boot, [2.5, 97.5]).tolist(),
                   "shapiro_p": stats.shapiro(los).pvalue}   # normality test (small p = not normal)

plt.figure(figsize=(8, 4))
plt.hist(los.clip(upper=36), bins=36, color="#4c72b0", edgecolor="white")
plt.axvline(los.median(), color="black", ls="--", label=f"median {los.median():.1f} h")
plt.axvline(los.quantile(.9), color="crimson", ls=":", label=f"P90 {los.quantile(.9):.1f} h")
plt.xlabel("Length of stay (h) (values > 36 h are grouped)")
plt.ylabel("Number of stays")
plt.legend()
figure("duree_distribution")

# Duration statistics for each value of a column
def by_group(col):
    g = cases.groupby(col)["duration_h"].agg(n="size", median="median",
                                             p90=lambda s: s.quantile(.9))
    return g.round(2).reset_index()


for col in ["acuity", "disposition", "arrival_transport"]:
    table(by_group(col), f"duration_by_{col}")  # one table for each of them

valid = cases.dropna(subset=["acuity"])
groups = [g["duration_h"].to_numpy() for i, g in valid.groupby("acuity")] # list of durations one array per acuity level
H, p = stats.kruskal(*groups) # Kruskal-Wallis: do the acuity levels have the same distribution of durations?
RES["kruskal_acuity"] = {"H": H, "p": p, "epsilon2": H / (len(valid) - 1), "n": len(valid)}

# Notched box plot
plt.figure(figsize=(8, 4))
levels = [a for a in sorted(valid["acuity"].unique()) if (valid["acuity"] == a).sum() >= 30]
plt.boxplot([valid.loc[valid["acuity"] == a, "duration_h"] for a in levels], notch=True,
            showfliers=False, patch_artist=True, boxprops=dict(facecolor="#c6dbef"),
            medianprops=dict(color="crimson", linewidth=1.8))
plt.xticks(range(1, len(levels) + 1),
           [f"{int(a)}\n(n={(valid['acuity'] == a).sum()})" for a in levels])
plt.xlabel("Triage acuity (1 = most urgent)")
plt.ylabel("Duration (h)")
figure("duree_par_acuite")

# Delay between entry and the first execution of each care activity
waits = [] # list of rows of the delay table
for act in [RECON, DISP]:
    first = log[log[ACT] == act].groupby(CASE)[TS].min() # time of the first execution of this activity in each stay
    delay = ((first - times["min"]).dt.total_seconds() / 60).dropna().rename("delay") # minutes since the first event of the stay
    j = cases[["acuity"]].join(delay, how="inner").dropna()  # keep stays that have this activity and a known acuity
    for acuity, g in j.groupby("acuity"): # one group per acuity level
        waits.append({"activity": act, "acuity": int(acuity), "n": len(g),
                      "median_delay_min": round(g["delay"].median(), 1)})
table(pd.DataFrame(waits), "delay_first_care")

#  Time elapsed between two consecutive events (waiting and execution)
tr = log[[CASE, ACT, TS]].copy()
tr["next"] = tr.groupby(CASE)[ACT].shift(-1) # activity that follows inside the same stay (NaN for the last event)
tr["minutes"] = (tr.groupby(CASE)[TS].shift(-1) - tr[TS]).dt.total_seconds() / 60 # minutes until the next event
trans = (tr.dropna(subset=["next"]).groupby([ACT, "next"])["minutes"] # count median and total time for each transition
         .agg(n="size", median_min="median", total_h=lambda s: s.sum() / 60).reset_index())
trans["share_total_time_pct"] = 100 * trans["total_h"] / trans["total_h"].sum()
table(trans.query("n >= 50").sort_values("total_h", ascending=False).round(1), "transitions")

# Model discovery
elog = pm4py.format_dataframe(log[[CASE, ACT, TS]].copy(), case_id=CASE,
                              activity_key=ACT, timestamp_key=TS)

dfg, start, end = pm4py.discover_dfg(elog) # dfg with frequencies
pm4py.save_vis_dfg(dfg, start, end, str(OUT / "dfg_frequence.png"), rankdir="TB")
perf, start, end = pm4py.discover_performance_dfg(elog) # dfg with time between activities
pm4py.save_vis_performance_dfg(perf, start, end, str(OUT / "dfg_performance.png"),
                               aggregation_measure="median", rankdir="TB")

vc = variants(log).value_counts()
RES["top10_coverage_pct"] = 100 * vc.head(10).sum() / vc.sum() # percentage of stays covered by the 10 most frequent variants
table(pd.DataFrame([{"variant": " > ".join(v), "n": int(n), "pct": round(100 * n / vc.sum(), 1)} 
                    for v, n in vc.head(10).items()]), "top_variants")

models = {
    "alpha": pm4py.discover_petri_net_alpha(elog),
    "heuristic": pm4py.discover_petri_net_heuristics(elog),
    "inductive_0": pm4py.discover_petri_net_inductive(elog, noise_threshold=0.0),
    "inductive_02": pm4py.discover_petri_net_inductive(elog, noise_threshold=0.2),
}

# Reference process model
reference_tree = parse(
    f"->( '{ENTER}', X(tau, *('{VITAL}', tau)), '{TRIAGE}', X(tau, *('{VITAL}', tau)), " # enter, optional vital checks, triage, optional vital checks
    f"X(tau, '{RECON}'), X(tau, *(X('{VITAL}', '{DISP}'), tau)), '{VITAL}', '{EXIT}' )") # optional reconciliation, loop of care, last check, discharge
models["reference"] = pm4py.convert_to_petri_net(reference_tree)

quality = [] # one row of quality measures per model
for name, (net, im, fm) in models.items():
    pm4py.save_vis_petri_net(net, im, fm, str(OUT / f"petri_{name}.png"))
    row = {"model": name, "places": len(net.places), "transitions": len(net.transitions),
           "arcs": len(net.arcs)}
    fit = pm4py.fitness_token_based_replay(elog, net, im, fm) # replay the log on the model with tokens
    row["fitness"] = fit["log_fitness"] # how much of the observed behaviour the model can replay
    row["fitting_traces_pct"] = fit["percentage_of_fitting_traces"] # percentage of traces replayed perfectly
    row["precision"] = pm4py.precision_token_based_replay(elog, net, im, fm) # does the model forbid what is not observed?
    row["generalization"] = pm4py.generalization_tbr(elog, net, im, fm)  # does it accept plausible unseen behaviour?
    row["simplicity"] = pm4py.simplicity_petri_net(net, im, fm) # is the net simple to read?
    quality.append({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
table(pd.DataFrame(quality), "model_quality")

# Readable model of the 5 most frequent variants
top = pm4py.filter_variants_top_k(elog, 5)
pm4py.save_vis_petri_net(*pm4py.discover_petri_net_inductive(top), str(OUT / "petri_top5.png"))

# Conformance diagnostics
net, im, fm = models["reference"]
diag = pm4py.conformance_diagnostics_alignments(elog, net, im, fm, return_diagnostics_dataframe=True)
diag = diag.set_index("case_id")
diag.index = diag.index.astype(cases.index.dtype)
cases["fitness_reference"] = diag["fitness"]
RES["alignment_reference"] = {"mean_fitness": diag["fitness"].mean(),
                         "conforming_pct": 100 * (diag["fitness"] >= 0.999999).mean()}

# Most frequent deviations
moves = {}  # counter of the deviations (type, activity) for number of times
aligned = pm4py.conformance_diagnostics_alignments(elog, net, im, fm)
for result in aligned: # one result per trace
    for in_log, in_model in result["alignment"]:
        if in_log == ">>" and in_model is not None: # nothing in the log but the model expects a visible step
            key = ("expected step missing", in_model)
        elif in_model == ">>":  # the log has an event the model cannot do at this point
            key = ("unexpected event at this position", in_log)
        else:
            continue
        moves[key] = moves.get(key, 0) + 1  # add 1 to the counter of this deviation
table(pd.DataFrame([{"type": k[0], "activity": k[1], "n": n} for k, n in
                    sorted(moves.items(), key=lambda kv: -kv[1])]), "reference_deviations")

plt.figure(figsize=(8, 4))
plt.hist(cases["fitness_reference"], bins=20, range=(0, 1), color="#55a868", edgecolor="white")
plt.xlabel("Alignment fitness per stay (reference process model)")
plt.ylabel("Number of stays")
figure("conformance_fitness")

abnormal = (cases["heartrate"].gt(100) | cases["resprate"].gt(20) |
            cases["o2sat"].lt(90) | cases["temperature"].ge(100))
rules = [] # one row per stay if true then the rule is violated
for case, g in log.groupby(CASE, sort=False):
    s = g[ACT].tolist()
    pos = lambda a: [i for i, x in enumerate(s) if x == a] # positions of an activity in the stay
    tri, vit, rec, dis = pos(TRIAGE), pos(VITAL), pos(RECON), pos(DISP)
    after_tri = [i for i in vit if tri and i > tri[0]] # vital sign checks that happen after the triage
    rules.append({
        CASE: case,
        "R1 Entry first, discharge last": not (s[0] == ENTER and s[-1] == EXIT),
        "R2 Vital signs repeated after triage": not after_tri,
        "R3 Reconciliation before the 1st dispensation": bool(dis) and not (rec and rec[0] < dis[0]),
        "R4 Vital sign check after the last dispensation":
            bool(dis) and not (vit and vit[-1] > dis[-1]),
        "R5 Triage abnormality followed by a check": bool(abnormal.get(case, False)) and not after_tri,
    })
rules = pd.DataFrame(rules).set_index(CASE)
applicable = {
    "R3": int(log.loc[log[ACT] == DISP, CASE].nunique()),
    "R4": int(log.loc[log[ACT] == DISP, CASE].nunique()),
    "R5": int(abnormal.sum()),
}
table(pd.DataFrame([{"rule": r, "applicable": applicable.get(r[:2], len(rules)),
                     "violations": int(rules[r].sum()),
                     "violations_pct": round(100 * rules[r].sum() / applicable.get(r[:2], len(rules)), 1)}
                    for r in rules.columns]), "rules")

# Pattern variants (phi signatures)
needed = ["acuity", "heartrate", "temperature", "o2sat", "arrival_transport"]
pat = cases.dropna(subset=needed).copy()
pat = pat[pat["arrival_transport"].str.upper() != "UNKNOWN"]
PROPS = {
    "P1 acuity 1-3": pat["acuity"] <= 3,
    "P2 fever (≥100 °F)": pat["temperature"] >= 100,
    "P3 tachycardia (>100)": pat["heartrate"] > 100,
    "P4 hypoxemia (<90 %)": pat["o2sat"] < 90,
    "P5 ambulance arrival": pat["arrival_transport"].str.upper() == "AMBULANCE",
}
phi = pd.DataFrame(PROPS).astype(int)  # 1 if the property is true, 0 otherwise
pat["signature"] = phi.astype(str).agg("".join, axis=1) # example 10001
pat["admitted"] = pat["disposition"].str.upper() == "ADMITTED"
RES["phi_n"] = {"included": len(pat), "excluded": len(cases) - len(pat),
                "signatures": int(pat["signature"].nunique())}

pv = (pat.groupby("signature").agg(n=("duration_h", "size"), median_duration_h=("duration_h", "median"),
                                   admitted_pct=("admitted", "mean"), events=("n_events", "median"),
                                   fitness_reference=("fitness_reference", "mean"))
      .reset_index().sort_values("n", ascending=False))
pv["admitted_pct"] *= 100
table(pv.query("n >= 30").round(2), "pattern_variants")

effects = [] # one row per property
for name in PROPS:
    yes, no = pat.loc[phi[name] == 1, "duration_h"], pat.loc[phi[name] == 0, "duration_h"] # durations with and without the property
    U, p = stats.mannwhitneyu(yes, no)  # Mann-Whitney test are the two groups different?
    effects.append({"property": name, "n_yes": len(yes), "median_yes": yes.median(),
                    "median_no": no.median(),
                    "admitted_yes_pct": 100 * pat.loc[phi[name] == 1, "admitted"].mean(),
                    "admitted_no_pct": 100 * pat.loc[phi[name] == 0, "admitted"].mean(),
                    "cliff_delta": 2 * U / (len(yes) * len(no)) - 1, "p": p})
effects = pd.DataFrame(effects).sort_values("p").reset_index(drop=True)
# Holm correction
effects["p_holm"] = np.minimum(np.maximum.accumulate(
    effects["p"] * (len(effects) - np.arange(len(effects)))), 1)
table(effects, "pattern_effects")

big = pv.query("n >= 30").head(8)
plt.figure(figsize=(8, 4.5))
plt.boxplot([pat.loc[pat["signature"] == s, "duration_h"] for s in big["signature"]],
            notch=True, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor="#c6dbef"), medianprops=dict(color="crimson", linewidth=1.8))
plt.xticks(range(1, len(big) + 1), [f"{s}\nn={n}" for s, n in zip(big["signature"], big["n"])])
plt.xlabel("φ signature (P1 to P5)")
plt.ylabel("Duration (h)")
figure("variantes_patterns")

# DFG of the two contrasting groups
for label, mask in [("acuite_1_3", pat["acuity"] <= 3), ("acuite_4_5", pat["acuity"] > 3)]:
    sub = elog[elog[C].astype(str).isin(pat.index[mask].astype(str))] # events of the stays of this group
    pm4py.save_vis_dfg(*pm4py.discover_dfg(sub), str(OUT / f"dfg_{label}.png"), rankdir="TB")

cases.reset_index().to_csv(OUT / "cases.csv", index=False)
(OUT / "results.json").write_text(
    json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("Results:", OUT.resolve())