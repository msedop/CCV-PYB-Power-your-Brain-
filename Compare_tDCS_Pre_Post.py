"""Exploratory, phase-matched within-surgeon PRE/POST tDCS comparison.

Run: python Compare_tDCS_Pre_Post.py
Dependencies: numpy pandas openpyxl matplotlib scikit-learn
Optional cleaned-FIF mode: scipy mne mne-connectivity
Edit CONFIGURATION below; original session outputs are never modified.
No epoch-level treatment hypothesis tests; one surgery is one replicate.
"""
from pathlib import Path
import re
import unicodedata
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ========================= CONFIGURATION =========================
PROJECT = Path(r"C:\Users\msedo\Documents\Power Your Brain")
# Enter each real output root (the folder containing Results, ICA, Event_segments).
# Remove unused PRE placeholders or add rows. Confirm clock alignment and that
# preprocessing, channel map, frequency bands and physiology rules are comparable.
SESSIONS = [
    dict(id="PRE_01", condition="Pre", root=PROJECT / "YOUR_PRE_SESSION_1" / "Outputs_Neurohoop_Physio_Corrected", verified=False, reference="CAR"),
    dict(id="PRE_02", condition="Pre", root=PROJECT / "YOUR_PRE_SESSION_2" / "Outputs_Neurohoop_Physio_Corrected", verified=False, reference="CAR"),
    dict(id="POST_01", condition="Post", root=PROJECT / "STIM_2_15_12_2026" / "Outputs_Neurohoop_Physio_Two_EDF", verified=False, reference="CAR"),
]
OUTPUT_DIR = PROJECT / "tDCS_Pre_Post_Comparison"
# Explicitly map equivalent labels only after checking surgical notes.
# Case, accents and extra whitespace are normalized automatically.
PHASE_ALIASES = {
    # "Apertura Externa": "Apertura Esternal",  # enable only if same procedure
    # "Inicio CEC": "Inicio Circulación Extracorporea (CEC)",
}
# Optional explicit inclusion/order. Empty means all phases shared by PRE/POST.
PHASES = []
MIN_PHYS_COVERAGE = .80
MIN_PHYS_SAMPLES = 2
MIN_EEG_COVERAGE = .80
ALLOW_MISSING_EEG_QC = False   # change only after independently reviewing quality
MIN_PRE_FOR_Z = 3            # descriptive z, NOT significance
# Optional: recompute spectral power, coherence & wPLI² from CLEANED event FIFs
# across ALL sessions. Separate outputs; never mixed with legacy summaries.
RUN_CLEANED_FIF_ANALYSIS = False
RUN_CSD = True               # secondary sensitivity analysis on same epochs
WINDOW_SECONDS = 60
EPOCH_SECONDS = 5
EPOCHS_PER_WINDOW = 8        # equal count, evenly selected from clean epochs
MIN_WINDOW_FRACTION = .50    # minimum accepted complete windows per phase
BANDS = {"Theta": (4.25, 8), "Alpha": (8.25, 13), "Beta": (13.25, 30)}
CHANNELS = ["P8","T8","F8","F4","C4","P4","Fz","Cz","O1","Oz","O2","Pz","P3","C3","F3","F7","T7","P7"]
PHYS = ["HR(bpm)", "SpO2(%)", "PI(%)", "RR(rpm)", "PR(bpm)"]
MAIN_RATIO = "FrontalTheta_ParietalAlpha"
PRIMARY = [MAIN_RATIO, "RegionalAbs_Frontal_Theta", "RegionalAbs_Parietal_Alpha", "HR(bpm)_mean", "RR(rpm)_mean", "conn_Theta", "conn_Alpha"]
FIF_PRIMARY = ["FrontalTheta_ParietalAlpha", "RegionalAbs_Frontal_Theta", "RegionalAbs_Parietal_Alpha",
               "coh_Theta_Frontal_Parietal", "coh_Alpha_Frontal_Parietal",
               "wpli2_debiased_Theta_Frontal_Parietal", "wpli2_debiased_Alpha_Frontal_Parietal"]
KEY = ["session_id", "condition", "phase"]
# ================================================================

def norm(value):
    s = unicodedata.normalize("NFKD", str(value))
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).casefold().split())

def phase(value):
    aliases = {norm(k): norm(v) for k, v in PHASE_ALIASES.items()}
    return aliases.get(norm(value), norm(value))

def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", norm(value)).strip("_") or "unnamed"

def require_unique(df, cols, context):
    if df.duplicated(cols).any():
        raise ValueError(f"{context}: duplicate keys {cols}: " +
                         str(df.loc[df.duplicated(cols, keep=False), cols].to_dict("records")))

def event_col(df):
    for c in ["event_label", "Event", "Evento"]:
        if c in df:
            if df[c].isna().any() or df[c].astype(str).str.strip().eq("").any():
                raise ValueError(f"Missing labels in {c}")
            return df[c].astype(str)
    raise ValueError(f"Missing event label column: {df.columns.tolist()}")

def numeric(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)

def validate_sessions():
    if len(SESSIONS) < 2 or {s["condition"] for s in SESSIONS} != {"Pre","Post"}:
        raise ValueError("Configure at least one Pre and one Post surgery.")
    if len({s["id"] for s in SESSIONS}) != len(SESSIONS):
        raise ValueError("Session IDs must be unique.")
    if len({Path(s["root"]).resolve() for s in SESSIONS}) != len(SESSIONS):
        raise ValueError("Do not enter the same surgery twice.")
    if len({s["reference"] for s in SESSIONS}) != 1 or any(s["reference"] not in ("CAR","CSD") for s in SESSIONS):
        raise ValueError("Legacy connectivity must use the same verified reference in all sessions.")
    for s in SESSIONS:
        p = Path(s["root"]) / "Results" / "merged_df.xlsx"
        if not p.is_file():
            raise FileNotFoundError(f"{s['id']}: edit root in SESSIONS. Missing {p}")
        if not s.get("verified", False):
            raise ValueError(f"{s['id']}: confirm clock alignment, phase labels, reference and comparable preprocessing; then set verified=True.")

def read_session(s):
    root = Path(s["root"])
    directory = root / "Results"
    df = pd.read_excel(directory / "merged_df.xlsx")
    df["source_event"] = event_col(df)
    df["phase"] = df["source_event"].map(phase)
    require_unique(df, ["phase"], f"{s['id']} phase labels (do not collapse repeat phases)")
    df["session_id"], df["condition"] = s["id"], s["condition"]
    df["source_root"], df["legacy_connectivity_reference"] = str(root), s["reference"]

    # Regional power is exported separately by the existing pipeline.
    regional = directory / "band_powers_by_region_with_alpha_and_highalpha.xlsx"
    if regional.is_file():
        r = pd.read_excel(regional)
        r["phase"] = event_col(r).map(phase)
        require_unique(r, ["phase","Region","Band"], str(regional))
        for col, prefix in [("Mean Absolute Power (μV²)", "RegionalAbs"),
                            ("Mean Relative Power (%)", "RegionalRel"),
                            ("Mean Regional Relative Power (%)", "RegionalRel")]:
            if col not in r:
                continue
            z = r.pivot(index="phase", columns=["Region","Band"], values=col)
            z.columns = [f"{prefix}_{a}_{b}" for a,b in z.columns]
            z = z.drop(columns=[c for c in z if c in df], errors="ignore")
            df = df.merge(z.reset_index(), on="phase", how="left", validate="one_to_one")

    # Original merged_df has physiological QC columns but drops EEG epoch counts.
    qc_path = root / "ICA" / "event_preprocessing_qc.csv"
    if qc_path.is_file():
        q = pd.read_csv(qc_path)
        q["phase"] = event_col(q).map(phase)
        require_unique(q, ["phase"], str(qc_path))
        q = q[["phase","usable_fraction","usable_seconds","duration_seconds"]].rename(
              columns={"usable_fraction":"eeg_usable_fraction","usable_seconds":"eeg_usable_seconds","duration_seconds":"eeg_duration_seconds"})
        df = df.merge(q, on="phase", how="left", validate="one_to_one")
    else:
        df["eeg_usable_fraction"] = np.nan
        warnings.warn(f"{s['id']}: missing {qc_path}. EEG masked unless explicitly allowed.")
    return df

def category(c):
    if c.startswith(("Absolute_", "Relative_", "RegionalAbs_", "RegionalRel_")) or c in (
            MAIN_RATIO, "FrontalTheta_ParietalHighAlpha","GlobalTheta_Alpha","GlobalTheta_HighAlpha"):
        return "spectral"
    if c.startswith(("conn_", "coh_", "wpli2_debiased_")):
        return "connectivity"
    if any(c == f"{p}_{stat}" for p in PHYS for stat in
           ["mean","std","var","iqr","range","above_high_per_valid_min","below_low_per_valid_min"]):
        return "physiology"
    if c == "Time_on_task (min)":
        return "duration"
    return None

def apply_qc(master):
    data = master.copy()
    eeg = numeric(data["eeg_usable_fraction"])
    eeg_ok = eeg.ge(MIN_EEG_COVERAGE) | (eeg.isna() & ALLOW_MISSING_EEG_QC)
    for c in data:
        cat = category(c)
        if cat is None:
            continue
        data[c] = numeric(data[c])
        if cat in ("spectral","connectivity"):
            data.loc[~eeg_ok,c] = np.nan
        elif cat == "physiology":
            p = next(p for p in PHYS if c.startswith(p+"_"))
            cov, n = p+"_coverage_fraction", p+"_n_valid"
            ok = (numeric(data[cov]).ge(MIN_PHYS_COVERAGE) & numeric(data[n]).ge(MIN_PHYS_SAMPLES)
                  if cov in data and n in data else pd.Series(False,index=data.index))
            if c.endswith("_per_valid_min"):
                sec = p+"_observable_transition_seconds"
                ok &= numeric(data[sec]).gt(0) if sec in data else False
            data.loc[~ok,c] = np.nan
    return data

def matched_phases(data):
    pre = set(data.loc[data.condition=="Pre","phase"])
    post = set(data.loc[data.condition=="Post","phase"])
    shared = pre & post
    if PHASES:
        requested = [phase(x) for x in PHASES]
        if not set(requested) <= shared:
            raise ValueError(f"Requested phases not present in both conditions: {set(requested)-shared}")
        return list(dict.fromkeys(requested))
    return [p for p in data.phase.unique() if p in shared]

def compare(data, features):
    """One value per surgery-phase; historical pre distribution vs post session."""
    require_unique(data, KEY, "comparison")
    rows = []
    for ph, g in data.groupby("phase", sort=False):
        for f in features:
            pre = numeric(g.loc[g.condition=="Pre",f]).dropna()
            mu = pre.mean()
            sd = pre.std(ddof=1)
            for _, r in g.loc[g.condition=="Post"].iterrows():
                value = r[f]
                delta = value - mu
                allow_ratio = category(f) != "connectivity" and mu > 0 and value >= 0
                rows.append(dict(phase=ph, feature=f, family=category(f),
                                 post_session=r.session_id, n_pre=len(pre),
                                 n_pre_missing=len({s["id"] for s in SESSIONS if s["condition"]=="Pre"})-len(pre),
                                 pre_mean=mu, pre_sd=sd, pre_median=pre.median(),
                                 pre_min=pre.min(), pre_max=pre.max(), post_value=value,
                                 absolute_change=delta,
                                 percent_change=100*delta/mu if allow_ratio else np.nan,
                                 log_ratio_db=10*np.log10(value/mu) if allow_ratio and value>0 and category(f)=="spectral" and not f.startswith(("RegionalRel_","Relative_")) else np.nan,
                                 z_vs_pre=delta/sd if len(pre)>=MIN_PRE_FOR_Z and sd>0 else np.nan,
                                 outside_pre_range=(bool(value<pre.min() or value>pre.max()) if len(pre)>=2 and pd.notna(value) else np.nan)))
    return pd.DataFrame(rows)

def plot_features(data, features, phases, out):
    out.mkdir(exist_ok=True, parents=True)
    for f in features:
        if f not in data or data[f].notna().sum()==0:
            continue
        fig, ax = plt.subplots(figsize=(max(8,1.8*len(phases)),4.8))
        for j, ph in enumerate(phases):
            group = data[data.phase==ph]
            for condition, color, shift in [("Pre","#536e8a",-.18),("Post","#d07a36",.18)]:
                y = group.loc[group.condition==condition,f].dropna().to_numpy()
                if not len(y):
                    continue
                x = j+shift+np.linspace(-.10,.10,len(y)) if len(y)>1 else np.array([j+shift])
                ax.scatter(x,y,color=color,s=32,alpha=.85,label=condition if j==0 else None)
                ax.hlines(np.mean(y),j+shift-.13,j+shift+.13,color=color,lw=3)
        ax.set_xticks(range(len(phases)), phases,rotation=25,ha="right")
        ax.set_ylabel(f); ax.set_title("Surgery-level observations by matched phase")
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0],[0],marker="o",color=c,label=l,linestyle="None") for l,c in [("Pre","#536e8a"),("Post","#d07a36")]])
        ax.grid(axis="y",alpha=.2); fig.tight_layout()
        fig.savefig(out/f"{slug(f)}.png",dpi=160); plt.close(fig)

def pca_analysis(data, features, out):
    """Phase-centered PCA: fit feature selection/scaling/loadings on PRE only."""
    pre = data[data.condition=="Pre"].copy()
    post = data[data.condition=="Post"].copy()
    cols = [c for c in features if c in pre and pre[c].notna().all()]
    # Remove constant features after subtracting phase-specific pre means.
    if pre.session_id.nunique()<2 or len(cols)<2:
        (out/"pca_status.txt").write_text("PCA skipped: >=2 pre surgeries and >=2 complete primary features required.\n")
        return
    ref = pre.groupby("phase")[cols].mean()
    A = pre[cols].to_numpy(dtype=float)-ref.loc[pre.phase,cols].to_numpy()
    B = post[cols].to_numpy(dtype=float)-ref.loc[post.phase,cols].to_numpy()
    keep = np.std(A,axis=0)>1e-12
    cols = list(np.array(cols)[keep]); A,B=A[:,keep],B[:,keep]
    if A.shape[1]<2 or np.linalg.matrix_rank(A-A.mean(0))<2:
        (out/"pca_status.txt").write_text("PCA skipped: insufficient variation/rank in pre features.\n")
        return
    scaler = StandardScaler().fit(A)
    model = PCA(n_components=2).fit(scaler.transform(A))
    pre_score = model.transform(scaler.transform(A))
    ok = np.isfinite(B).all(axis=1)
    post_score = np.full((len(B),2),np.nan)
    if ok.any(): post_score[ok] = model.transform(scaler.transform(B[ok]))
    scores = pd.concat([pre[KEY],post[KEY]],ignore_index=True)
    scores[["PC1","PC2"]]=np.vstack([pre_score,post_score])
    scores.to_csv(out/"pca_scores.csv",index=False)
    pd.DataFrame(model.components_.T,index=cols,columns=["PC1","PC2"]).to_csv(out/"pca_loadings.csv")
    pd.DataFrame({"feature":cols,"scale_mean":scaler.mean_,"scale_sd":scaler.scale_}).to_csv(out/"pca_scaler.csv",index=False)
    ref[cols].to_csv(out/"pca_pre_phase_reference.csv")
    (out/"pca_status.txt").write_text(f"Exploratory PCA of deviations from matched PRE-phase means. Features: {cols}. POST rows missing a feature are not projected. Explained variance: {model.explained_variance_ratio_.tolist()}.\n")
    fig,ax=plt.subplots(figsize=(8,6))
    for cond,color in [("Pre","#536e8a"),("Post","#d07a36")]:
        g=scores[scores.condition==cond]; ax.scatter(g.PC1,g.PC2,label=cond,c=color,alpha=.8)
        if cond=="Post":
            for _,r in g.dropna(subset=["PC1","PC2"]).iterrows(): ax.annotate(f"{r.session_id}: {r.phase}",(r.PC1,r.PC2),fontsize=7)
    ax.set_xlabel(f"PC1 ({model.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({model.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Pre-trained PCA: phase-centered activity"); ax.legend(); fig.tight_layout()
    fig.savefig(out/"pca_pre_post.png",dpi=160); plt.close(fig)

def report(data, features, primary, out):
    out.mkdir(parents=True,exist_ok=True)
    phases=matched_phases(data)
    presence=pd.crosstab(data.phase,data.session_id)
    presence.to_csv(out/"phase_availability.csv")
    if not phases: raise ValueError("No matching surgical phases. Check phase_availability.csv and PHASE_ALIASES.")
    data=data[data.phase.isin(phases)].copy()
    data.to_csv(out/"matched_session_phase_features.csv",index=False)
    stats=compare(data,features)
    stats.to_csv(out/"all_feature_comparisons.csv",index=False)
    if not stats.absolute_change.notna().any():
        warnings.warn("No usable matched pre/post feature values; inspect coverage and alignment.")
    stats[stats.feature.isin(primary)].to_csv(out/"primary_feature_comparisons.csv",index=False)
    # Equal weight phases only if complete in *every* session for a feature.
    totals=[]
    ids=[s["id"] for s in SESSIONS]
    for f in features:
        p=data.pivot(index="session_id",columns="phase",values=f).reindex(index=ids,columns=phases)
        common=p.columns[p.notna().all(axis=0)]
        if len(common):
            for sid,v in p[common].mean(axis=1).items():
                totals.append(dict(session_id=sid,condition=data.loc[data.session_id==sid,"condition"].iloc[0],feature=f,
                                   n_matched_phases=len(common),matched_phases=" | ".join(common),mean_equal_phase_weight=v))
    pd.DataFrame(totals,columns=["session_id","condition","feature","n_matched_phases","matched_phases","mean_equal_phase_weight"]).to_csv(out/"equal_phase_weight_summary.csv",index=False)
    extra = ["Time_on_task (min)", "HR(bpm)_above_high_per_valid_min", "RR(rpm)_mean"]
    plot_features(data,list(dict.fromkeys(primary+extra)),phases,out/"primary_plots")
    pca_analysis(data,primary,out)

def extract_fif(data, out):
    """Optional independent standardized analysis on existing cleaned event FIFs."""
    import mne
    from mne_connectivity import spectral_connectivity_epochs
    from scipy.signal import welch
    from scipy.integrate import simpson
    sessions={s["id"]:s for s in SESSIONS}
    idx=np.tril_indices(len(CHANNELS),k=-1)
    a,b=idx
    regions={name:np.array([c.startswith(letter) for c in CHANNELS]) for name,letter in
             [("Frontal","F"),("Central","C"),("Parietal","P"),("Temporal","T"),("Occipital","O")]}
    frontal,parietal=regions["Frontal"],regions["Parietal"]
    masks={"Global":np.ones(len(a),bool),"Frontal_Frontal":frontal[a]&frontal[b],
           "Parietal_Parietal":parietal[a]&parietal[b],
           "Frontal_Parietal":(frontal[a]&parietal[b])|(parietal[a]&frontal[b])}
    rows=[]; qc=[]; channel_rows=[]; edge_rows=[]
    out.mkdir(parents=True,exist_ok=True)
    if WINDOW_SECONDS%EPOCH_SECONDS or not 2<=EPOCHS_PER_WINDOW<=WINDOW_SECONDS//EPOCH_SECONDS:
        raise ValueError("Window must contain an integer number of epochs and >=2 selected epochs.")
    for _,r in data.iterrows():
        if "event_index" not in r or pd.isna(r.event_index):
            raise ValueError("Legacy merged_df must contain event_index to map to FIF files.")
        k=int(r.event_index)
        if k<1 or k!=r.event_index:
            raise ValueError("Expected 1-based integer event_index from existing coherence export.")
        p=Path(sessions[r.session_id]["root"])/"Event_segments"/f"event_{k:03d}_raw.fif"
        if not p.is_file(): raise FileNotFoundError(p)
        print(f"FIF: {r.session_id} / {r.phase} / {p.name}",flush=True)
        raw=mne.io.read_raw_fif(p,preload=True,verbose=False)
        try:
            if not set(CHANNELS)<=set(raw.ch_names): raise ValueError(f"{p}: missing required scalp channels.")
            if set(raw.info["bads"]) & set(CHANNELS): raise ValueError(f"{p}: unresolved bad scalp channels.")
            raw.pick(CHANNELS).reorder_channels(CHANNELS)
            fs=float(raw.info["sfreq"])
            if not np.isclose(fs,250): raise ValueError(f"{p}: expected 250 Hz, got {fs}. Standardize preprocessing.")
            # Event FIFs were reconstructed and annotated by original preprocessing.
            # Ensure surgical annotation for the expected event is present.
            labels={phase(x) for x in raw.annotations.description if not str(x).lower().startswith(("bad","edge"))}
            if r.phase not in labels: raise ValueError(f"{p}: expected phase {r.phase!r}, found {labels}. Verify file mapping.")
            duration=raw.n_times/fs
            nw=int(duration//WINDOW_SECONDS)
            meta=dict(session_id=r.session_id,condition=r.condition,phase=r.phase)
            if nw==0:
                qc.append({**meta,"window_index":-1,"n_clean_epochs":0,"accepted":False,"reason":"shorter than one complete window"})
                continue
            # Re-reference all 18 on the same montage. Both branches use same epochs.
            raw.set_eeg_reference("average",projection=False,verbose=False)
            epochs=mne.make_fixed_length_epochs(raw,duration=EPOCH_SECONDS,overlap=0.,
                    preload=True,reject_by_annotation=True,verbose=False)
            times=(epochs.events[:,0]-raw.first_samp)/fs
            for wi in range(nw):
                ids=np.flatnonzero((times>=wi*WINDOW_SECONDS-1e-8)&
                                   (times+EPOCH_SECONDS<=(wi+1)*WINDOW_SECONDS+1e-8))
                accepted=len(ids)>=EPOCHS_PER_WINDOW
                wm={**meta,"window_index":wi,"window_start_s":wi*WINDOW_SECONDS,
                    "phase_fraction":(wi+.5)*WINDOW_SECONDS/duration}
                qc.append({**wm,"n_clean_epochs":len(ids),"accepted":accepted,"reason":"" if accepted else "too few clean epochs"})
                if not accepted: continue
                chosen=ids[np.linspace(0,len(ids)-1,EPOCHS_PER_WINDOW).round().astype(int)]
                ep=epochs[chosen]
                branches={"CAR18":ep}
                if RUN_CSD:
                    branches["CSD18"]=mne.preprocessing.compute_current_source_density(
                        ep,sphere="auto",lambda2=1e-5,stiffness=4,n_legendre_terms=50,copy=True)
                for branch,es in branches.items():
                    x=es.get_data()
                    if not np.isfinite(x).all(): raise ValueError(f"{p}: nonfinite cleaned EEG/CSD.")
                    ff,psd=welch(x,fs=fs,nperseg=int(fs*EPOCH_SECONDS),axis=-1)
                    psd=psd.mean(axis=0)*1e12  # µV²/Hz or µV²/m⁴/Hz
                    w={**wm,"branch":branch,"n_epochs":EPOCHS_PER_WINDOW}
                    v={}
                    for band,(lo,hi) in BANDS.items():
                        take=(ff>=lo)&(ff<=hi)
                        power=simpson(psd[:,take],x=ff[take],axis=-1)
                        for name,mask in regions.items(): w[f"RegionalAbs_{name}_{band}"]=float(power[mask].mean())
                        v[band]=power
                        for ci,c in enumerate(CHANNELS):
                            channel_rows.append({**wm,"branch":branch,"band":band,"channel":c,"power":power[ci]})
                    den=v["Alpha"][parietal].mean()
                    w[MAIN_RATIO]=v["Theta"][frontal].mean()/den if den>0 else np.nan
                    for method in ["coh","wpli2_debiased"]:
                        # One computation for three disjoint bands. Explicit unique edges.
                        con=spectral_connectivity_epochs(x,method=method,indices=idx,sfreq=fs,
                             mode="multitaper",fmin=tuple(v[0] for v in BANDS.values()),
                             fmax=tuple(v[1] for v in BANDS.values()),faverage=True,n_jobs=1,verbose=False)
                        vals=np.asarray(con.get_data()).reshape(len(a),len(BANDS))
                        for bi,band in enumerate(BANDS):
                            arr=vals[:,bi]
                            for name,mask in masks.items():
                                good=arr[mask]; good=good[np.isfinite(good)]
                                w[f"{method}_{band}_{name}"]=good.mean() if len(good) else np.nan
                            for ei,(i,j) in enumerate(zip(a,b)):
                                edge_rows.append({**wm,"branch":branch,"method":method,"band":band,"channel_a":CHANNELS[i],"channel_b":CHANNELS[j],"value":arr[ei]})
                    rows.append(w)
        finally: raw.close()
    quality=pd.DataFrame(qc)
    quality.to_csv(out/"window_qc.csv",index=False)
    if not rows: raise ValueError("No usable complete EEG windows; inspect window_qc.csv.")
    win=pd.DataFrame(rows); chan=pd.DataFrame(channel_rows); edge=pd.DataFrame(edge_rows)
    win.to_csv(out/"window_features.csv",index=False)
    chan.to_csv(out/"channel_window_power.csv",index=False)
    edge.to_csv(out/"edge_window_connectivity.csv",index=False)
    valid=quality.groupby(KEY,as_index=False).accepted.mean().rename(columns={"accepted":"window_coverage"})
    valid.to_csv(out/"phase_window_coverage.csv",index=False)
    good=valid[valid.window_coverage>=MIN_WINDOW_FRACTION][KEY]
    for branch in win.branch.unique():
        dest=out/branch; dest.mkdir(exist_ok=True)
        w=win[win.branch==branch].merge(good,on=KEY,how="inner",validate="many_to_one")
        if w.empty: continue
        features=[c for c in w if category(c) in ("spectral","connectivity")]
        agg=w.groupby(KEY,as_index=False)[features].mean()
        if not matched_phases(agg):
            agg.to_csv(dest/"unmatched_session_phase_features.csv",index=False)
            (dest/"status.txt").write_text("No matched phase passed QC in both conditions.\n")
            continue
        report(agg,features,FIF_PRIMARY,dest)
        # One value per surgery and phase for channel/edge differences.
        c=chan[chan.branch==branch].merge(good,on=KEY,how="inner",validate="many_to_one")
        e=edge[edge.branch==branch].merge(good,on=KEY,how="inner",validate="many_to_one")
        c=c.groupby(KEY+["band","channel"],as_index=False).power.mean()
        e=e.groupby(KEY+["method","band","channel_a","channel_b"],as_index=False).value.mean()
        spatial_figures(c,e,branch,dest)
        plot_window_profiles(w,FIF_PRIMARY,dest)

def spatial_figures(c,e,branch,dest):
    import mne
    info=mne.create_info(CHANNELS,250,"eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    for name,d,keys,val in [("channel",c,["phase","band","channel"],"power"),
                             ("edge",e,["phase","method","band","channel_a","channel_b"],"value")]:
        pre=d[d.condition=="Pre"].groupby(keys)[val].agg(["mean","count"]).reset_index()
        p=d[d.condition=="Post"].merge(pre,on=keys,how="inner",validate="many_to_one")
        p["delta"]=p[val]-p["mean"]
        if name=="channel":
            good=(p[val]>0)&(p["mean"]>0)
            p["delta_db"]=np.nan
            p.loc[good,"delta_db"]=10*np.log10(p.loc[good,val]/p.loc[good,"mean"])
        p.to_csv(dest/f"{name}_pre_post_differences.csv",index=False)
        groups=["session_id","phase","band"]+(["method"] if name=="edge" else [])
        for key,g in p.groupby(groups):
            filename="_".join(slug(x) for x in key)
            if name=="channel":
                g=g.set_index("channel").reindex(CHANNELS)
                vectors=[g["mean"].to_numpy(),g[val].to_numpy(),g.delta_db.to_numpy()]
                if not all(np.isfinite(v).all() for v in vectors): continue
                lim=max(np.max(vectors[0]),np.max(vectors[1]),1e-15)
                dl=max(np.max(np.abs(vectors[2])),1e-9)
                fig,axs=plt.subplots(1,3,figsize=(10,3.8))
                for ax,v,t,cm,limits in zip(axs,vectors,["Pre mean","Post","Post / Pre (dB)"],
                                                ["viridis","viridis","RdBu_r"],[(0,lim),(0,lim),(-dl,dl)]):
                    im,_=mne.viz.plot_topomap(v,info,axes=ax,cmap=cm,vlim=limits,show=False)
                    fig.colorbar(im,ax=ax,shrink=.7,label="dB" if t.endswith("(dB)") else ("µV²" if branch=="CAR18" else "µV²/m⁴"))
                    ax.set_title(t)
            else:
                matrices=[]
                for col in ["mean",val,"delta"]:
                    mat=np.full((len(CHANNELS),len(CHANNELS)),np.nan)
                    for _,r in g.iterrows():
                        i,j=CHANNELS.index(r.channel_a),CHANNELS.index(r.channel_b)
                        mat[i,j]=mat[j,i]=r[col]
                    matrices.append(mat)
                fig,axs=plt.subplots(1,3,figsize=(14,4.7))
                if not np.isfinite(matrices[2]).any(): continue
                lim=max(np.nanmax(np.abs(matrices[2])),1e-9)
                signed=key[-1]=="wpli2_debiased"
                for ax,v,t,(lo,hi),cm in zip(axs,matrices,["Pre mean","Post","Post − Pre"],
                                      [(-1 if signed else 0,1),(-1 if signed else 0,1),(-lim,lim)],
                                      ["RdBu_r" if signed else "viridis","RdBu_r" if signed else "viridis","RdBu_r"]):
                    im=ax.imshow(v,vmin=lo,vmax=hi,cmap=cm)
                    ax.set_xticks(range(len(CHANNELS)),CHANNELS,rotation=90,fontsize=6)
                    ax.set_yticks(range(len(CHANNELS)),CHANNELS,fontsize=6); ax.set_title(t)
                    fig.colorbar(im,ax=ax,shrink=.7)
            fig.suptitle(" | ".join(map(str,key))); fig.tight_layout()
            fig.savefig(dest/f"{name}_{filename}.png",dpi=150); plt.close(fig)

def plot_window_profiles(w,features,dest):
    folder=dest/"window_profiles"; folder.mkdir(exist_ok=True)
    for ph,group in w.groupby("phase"):
        for feature in features:
            if feature not in group: continue
            fig,ax=plt.subplots(figsize=(8,4))
            for (sid,cond),g in group.groupby(["session_id","condition"]):
                g=g.sort_values("window_index")
                # Insert gaps for rejected windows; do not interpolate missing data.
                g=g.set_index("window_index").reindex(range(int(g.window_index.max())+1))
                ax.plot(g.phase_fraction*100,g[feature],".-",alpha=.8,label=sid,color="#536e8a" if cond=="Pre" else "#d07a36")
            ax.set_xlabel("Relative phase completion (%)"); ax.set_ylabel(feature); ax.set_title(ph)
            ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(folder/f"{slug(ph)}_{slug(feature)}.png",dpi=140); plt.close(fig)

def main():
    validate_sessions()
    # Unique run directory protects previous comparison outputs.
    out=OUTPUT_DIR / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    configuration=dict(sessions=SESSIONS,phase_aliases=PHASE_ALIASES,phases=PHASES,
        min_phys_coverage=MIN_PHYS_COVERAGE,min_phys_samples=MIN_PHYS_SAMPLES,
        min_eeg_coverage=MIN_EEG_COVERAGE,allow_missing_eeg_qc=ALLOW_MISSING_EEG_QC,
        min_pre_for_z=MIN_PRE_FOR_Z,run_cleaned_fif=RUN_CLEANED_FIF_ANALYSIS,run_csd=RUN_CSD,
        window_seconds=WINDOW_SECONDS,epoch_seconds=EPOCH_SECONDS,epochs_per_window=EPOCHS_PER_WINDOW,
        min_window_fraction=MIN_WINDOW_FRACTION,bands=BANDS,channels=CHANNELS)
    (out/"configuration.json").write_text(json.dumps(configuration,default=str,indent=2),encoding="utf-8")
    master=pd.concat([read_session(s) for s in SESSIONS],ignore_index=True)
    master.to_csv(out/"master_original_features.csv",index=False)
    data=apply_qc(master)
    data.to_csv(out/"master_qc_filtered_features.csv",index=False)
    features=[c for c in data if category(c)]
    if not features: raise ValueError("No recognized features in session exports.")
    report(data,features,PRIMARY,out/"legacy_summary")
    (out/"interpretation.txt").write_text(
        "Exploratory within-surgeon comparison; one surgery is one replicate. No causal inference or epoch-level p-values. "
        "Matched phases require comparable complexity, performance and acquisition. Missing or low-coverage values are not imputed. "
        "Legacy connectivity contains global coherence, not numerical wPLI or regional connectivity. Only optional cleaned-FIF mode recomputes those. "
        "Resting EEG normalization requires comparably cleaned resting recordings, which the original pipeline does not export. "
        "Physiology threshold rates use each recording's existing resting reference; waveform HRV and fixed pre-reference crossings are not recoverable from summary files. "
        "PCA is exploratory, phase-centered and fitted only on PRE. Descriptive z-scores are not tests.\n",encoding="utf-8")
    if RUN_CLEANED_FIF_ANALYSIS:
        phases=matched_phases(data)
        extract_fif(master[master.phase.isin(phases)],out/"cleaned_fif_analysis")
    print(f"Completed: {out}")

if __name__=="__main__":
    main()
