"""Unified cleaned-FIF EEG analysis for phase-matched PRE/POST tDCS comparison.

Run: python Compare_tDCS_Pre_Post_FIF.py
Dependencies: numpy pandas matplotlib scikit-learn scipy mne mne-connectivity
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
# Enter each output root containing Event_segments, or the Event_segments folder itself.
# Confirm event alignment and comparable cleaning before setting verified=True.
# Optional per-session event_map: {"Cirugía": "event_005_raw.fif"} if annotations missing.
SESSIONS = [
    dict(id="PRE_01", condition="Pre", root=PROJECT / "YOUR_PRE_SESSION_1" / "Outputs_Neurohoop_Physio_Corrected", verified=False),
    dict(id="PRE_02", condition="Pre", root=PROJECT / "YOUR_PRE_SESSION_2" / "Outputs_Neurohoop_Physio_Corrected", verified=False),
    dict(id="PRE_03", condition="Pre", root=PROJECT / "YOUR_PRE_SESSION_3" / "Outputs_Neurohoop_Physio_Corrected", verified=False),
    dict(id="POST_01", condition="Post", root=PROJECT / "STIM_2_15_12_2026" / "Outputs_Neurohoop_Physio_Two_EDF", verified=False),
]
OUTPUT_DIR = PROJECT / "tDCS_Unified_FIF_Comparison"
# Explicitly map equivalent labels only after checking surgical notes.
# Case, accents and extra whitespace are normalized automatically.
PHASE_ALIASES = {
    # "Apertura Externa": "Apertura Esternal",  # enable only if same procedure
    # "Inicio CEC": "Inicio Circulación Extracorporea (CEC)",
}
# Restrict analysis to these five shared stages. No later stages are analyzed.
PHASES = ["Apertura Esternal", "Disección", "Inicio Circulación Extracorporea (CEC)",
          "Clampaje Aorta", "Cirugía"]
MIN_PRE_FOR_Z = 3
RUN_CSD = True               # CAR18 primary; CSD18 sensitivity, separately reported
ANALYSES = ["common_phases", "matched_duration"]
WINDOW_SECONDS = 60
EPOCH_SECONDS = 5
EPOCHS_PER_WINDOW = 8        # equal count from each accepted window
MIN_WINDOW_FRACTION = .50    # minimum accepted complete windows per phase
MIN_WINDOWS = 1             # raise to 2+ for a stricter QC sensitivity analysis
BANDS = {"Delta": (1, 4), "Theta": (4.25, 8), "Alpha": (8.25, 13),
         "Low Alpha": (8.25, 10), "High Alpha": (10.25, 13),
         "Beta": (13.25, 30), "Low Beta": (13.25, 20),
         "High Beta": (20.25, 30), "Gamma": (30.25, 40)}
CONNECTIVITY_BANDS = {k: BANDS[k] for k in ("Theta", "Alpha", "Beta")}
PLOT_SPATIAL = True          # differential topomaps + connectivity matrices
CHANNELS = ["P8","T8","F8","F4","C4","P4","Fz","Cz","O1","Oz","O2","Pz","P3","C3","F3","F7","T7","P7"]
MAIN_RATIO = "FrontalTheta_ParietalAlpha"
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

def numeric(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)

def event_folder(session):
    root=Path(session["root"])
    return root / "Event_segments" if (root/"Event_segments").is_dir() else root

def validate_sessions():
    if len(SESSIONS)<2 or {s["condition"] for s in SESSIONS}!={"Pre","Post"}:
        raise ValueError("Configure at least one Pre and one Post surgery.")
    if len({s["id"] for s in SESSIONS})!=len(SESSIONS):
        raise ValueError("Session IDs must be unique.")
    if len({event_folder(s).resolve() for s in SESSIONS})!=len(SESSIONS):
        raise ValueError("Do not enter the same surgery twice.")
    if not PHASES or len(set(map(phase,PHASES)))!=len(PHASES):
        raise ValueError("Configure unique common surgical phases.")
    if WINDOW_SECONDS%EPOCH_SECONDS or not 2<=EPOCHS_PER_WINDOW<=WINDOW_SECONDS//EPOCH_SECONDS:
        raise ValueError("Window must contain whole epochs, with >=2 selected epochs.")
    if not 0<MIN_WINDOW_FRACTION<=1 or MIN_WINDOWS<1:
        raise ValueError("Invalid QC configuration.")
    if not ANALYSES or not set(ANALYSES)<= {"common_phases","matched_duration"}:
        raise ValueError("Unknown analysis strategy.")
    for session in SESSIONS:
        d=event_folder(session)
        if not d.is_dir() or not list(d.glob("event_*_raw.fif")):
            raise FileNotFoundError(f"{session['id']}: no event_*_raw.fif files in {d}. Check SESSIONS.")
        if not session.get("verified",False):
            raise ValueError(f"{session['id']}: confirm event synchronization and comparable EEG cleaning; set verified=True.")

def labels_from_raw(raw):
    # Crop-generated boundary annotations may have zero duration.
    return {phase(label) for label,duration in zip(raw.annotations.description,raw.annotations.duration)
            if duration>0.5/raw.info["sfreq"] and not str(label).strip().lower().startswith(("bad","edge"))}

def discover_fif(out):
    import mne
    requested=set(map(phase,PHASES))
    rows=[]
    for session in SESSIONS:
        folder=event_folder(session)
        mapping={phase(k):v for k,v in session.get("event_map",{}).items()}
        if not set(mapping)<=requested or len(set(mapping.values()))!=len(mapping):
            raise ValueError(f"{session['id']}: event_map has duplicate files or unknown phases.")
        files=sorted(folder.glob("event_*_raw.fif"))
        if not set(mapping.values())<={p.name for p in files}:
            raise FileNotFoundError(f"{session['id']}: event_map includes nonexistent files.")
        manual={v:k for k,v in mapping.items()}
        for p in files:
            raw=mne.io.read_raw_fif(p,preload=False,verbose=False)
            try:
                labels=labels_from_raw(raw)
                matches=labels & requested
                if p.name in manual:
                    selected=manual[p.name]
                    if labels and (selected not in labels or len(matches)>1):
                        raise ValueError(f"{p}: manual mapping contradicts annotations {labels}.")
                elif len(matches)>1:
                    raise ValueError(f"{p}: multiple requested phase labels {matches}. Verify segment boundaries.")
                elif len(matches)==1:
                    selected=next(iter(matches))
                else:
                    selected=None
                if selected is not None and labels and labels!={selected}:
                    raise ValueError(f"{p}: contains other positive-duration annotations {labels}; verify this is a single surgical phase.")
                rows.append(dict(session_id=session["id"],condition=session["condition"],
                                 phase=selected,file=str(p),duration_s=raw.n_times/raw.info["sfreq"],
                                 sfreq=raw.info["sfreq"],annotations=" | ".join(sorted(labels)),
                                 mapping="manual" if p.name in manual else "annotation",
                                 selected=selected is not None))
            finally: raw.close()
    inventory=pd.DataFrame(rows)
    inventory.to_csv(out/"fif_inventory.csv",index=False)
    data=inventory[inventory.selected].copy()
    require_unique(data,KEY,"FIF inventory; ambiguous repeated phases")
    ids=[s["id"] for s in SESSIONS]
    presence=pd.crosstab(data.phase,data.session_id).reindex(index=list(map(phase,PHASES)),columns=ids,fill_value=0)
    presence.to_csv(out/"phase_availability.csv")
    if not (presence==1).all().all():
        raise ValueError("Not every requested phase has exactly one FIF in every session. Inspect fif_inventory.csv / phase_availability.csv, then configure PHASE_ALIASES or event_map.")
    data["phase_order"]=data.phase.map({phase(p):i for i,p in enumerate(PHASES)})
    return data.sort_values(["phase_order","condition","session_id"]).reset_index(drop=True)

def category(c):
    if c.startswith(("Absolute_", "Relative_", "RegionalAbs_", "RegionalRel_")) or c in (
            MAIN_RATIO, "FrontalTheta_ParietalHighAlpha","GlobalTheta_Alpha","GlobalTheta_HighAlpha"):
        return "spectral"
    if c.startswith(("coh_", "wpli2_debiased_")):
        return "connectivity"
    return None

def matched_phases(data):
    ids=set(s["id"] for s in SESSIONS)
    return [phase(p) for p in PHASES if set(data.loc[data.phase==phase(p),"session_id"])==ids]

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
    plot_features(data,primary,phases,out/"primary_plots")
    pca_analysis(data,primary,out)

def extract_fif(data, out):
    """Unified feature extraction on existing cleaned event FIFs."""
    import mne
    from mne_connectivity import spectral_connectivity_epochs
    from scipy.signal import welch
    from scipy.integrate import simpson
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
        p=Path(r.file)
        print(f"FIF: {r.session_id} / {r.phase} / {p.name}",flush=True)
        raw=mne.io.read_raw_fif(p,preload=True,verbose=False)
        try:
            if not set(CHANNELS)<=set(raw.ch_names): raise ValueError(f"{p}: missing required scalp channels.")
            if set(raw.info["bads"]) & set(CHANNELS): raise ValueError(f"{p}: unresolved bad scalp channels.")
            raw.pick(CHANNELS).reorder_channels(CHANNELS)
            if set(raw.get_channel_types())!={"eeg"}:
                raise ValueError(f"{p}: expected EEG potentials, not already CSD-transformed data.")
            # Same standard geometry as the original Neurohoop pipeline.
            raw.set_montage(mne.channels.make_standard_montage("standard_1020"),on_missing="raise")
            fs=float(raw.info["sfreq"])
            if not np.isclose(fs,250): raise ValueError(f"{p}: expected 250 Hz, got {fs}. Standardize preprocessing.")
            # Event FIFs were reconstructed and annotated by original preprocessing.
            # Ensure surgical annotation for the expected event is present.
            labels=labels_from_raw(raw)
            if r.phase not in labels and not (r.mapping=="manual" and not labels):
                raise ValueError(f"{p}: expected phase {r.phase!r}, found {labels}. Verify file mapping.")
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
                qc[-1]["selected_epoch_start_s"]=";".join(f"{times[i]:.3f}" for i in chosen)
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
                    take_total=(ff>=1)&(ff<=40)
                    total=simpson(psd[:,take_total],x=ff[take_total],axis=-1)
                    for band,(lo,hi) in BANDS.items():
                        take=(ff>=lo)&(ff<=hi)
                        power=simpson(psd[:,take],x=ff[take],axis=-1)
                        w[f"Absolute_{band}"]=float(power.mean())
                        w[f"Relative_{band}"]=100*float(power.sum()/total.sum()) if total.sum()>0 else np.nan
                        for name,mask in regions.items():
                            w[f"RegionalAbs_{name}_{band}"]=float(power[mask].mean())
                            w[f"RegionalRel_{name}_{band}"]=100*float(power[mask].sum()/total[mask].sum()) if total[mask].sum()>0 else np.nan
                        v[band]=power
                        for ci,c in enumerate(CHANNELS):
                            channel_rows.append({**wm,"branch":branch,"band":band,"channel":c,"power":power[ci]})
                    den=v["Alpha"][parietal].mean()
                    w[MAIN_RATIO]=v["Theta"][frontal].mean()/den if den>0 else np.nan
                    den_hi=v["High Alpha"][parietal].mean()
                    w["FrontalTheta_ParietalHighAlpha"]=v["Theta"][frontal].mean()/den_hi if den_hi>0 else np.nan
                    for name,band in [("GlobalTheta_Alpha","Alpha"),("GlobalTheta_HighAlpha","High Alpha")]:
                        d=v[band].mean()
                        w[name]=v["Theta"].mean()/d if d>0 else np.nan
                    for method in ["coh","wpli2_debiased"]:
                        # One computation for three disjoint bands. Explicit unique edges.
                        con=spectral_connectivity_epochs(x,method=method,indices=idx,sfreq=fs,
                             mode="multitaper",fmin=tuple(v[0] for v in CONNECTIVITY_BANDS.values()),
                             fmax=tuple(v[1] for v in CONNECTIVITY_BANDS.values()),faverage=True,n_jobs=1,verbose=False)
                        vals=np.asarray(con.get_data()).reshape(len(a),len(CONNECTIVITY_BANDS))
                        for bi,band in enumerate(CONNECTIVITY_BANDS):
                            arr=vals[:,bi]
                            for name,mask in masks.items():
                                good=arr[mask]; good=good[np.isfinite(good)]
                                w[f"{method}_{band}_{name}"]=good.mean() if len(good)==int(mask.sum()) and len(good) else np.nan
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
    for strategy in ANALYSES:
        selected,audit=select_windows(quality,data,strategy)
        folder=out/strategy; folder.mkdir(exist_ok=True)
        audit.to_csv(folder/"phase_selection_audit.csv",index=False)
        selected.to_csv(folder/"selected_windows.csv",index=False)
        if selected.empty:
            (folder/"status.txt").write_text("No phase passed QC in every session. Inspect phase_selection_audit.csv.\n")
            continue
        keys=KEY+["window_index"]
        for branch in win.branch.unique():
            dest=folder/branch; dest.mkdir(exist_ok=True)
            w=win[win.branch==branch].merge(selected[keys],on=keys,how="inner",validate="one_to_one")
            features=[c for c in w if category(c)]
            agg=w.groupby(KEY,as_index=False)[features].mean()
            report(agg,features,FIF_PRIMARY,dest)
            c=chan[chan.branch==branch].merge(selected[keys],on=keys,how="inner",validate="many_to_one")
            e=edge[edge.branch==branch].merge(selected[keys],on=keys,how="inner",validate="many_to_one")
            c=c.groupby(KEY+["band","channel"],as_index=False).power.mean()
            e=e.groupby(KEY+["method","band","channel_a","channel_b"],as_index=False).value.mean()
            c.to_csv(dest/"channel_phase_power.csv",index=False)
            e.to_csv(dest/"edge_phase_connectivity.csv",index=False)
            if PLOT_SPATIAL:
                spatial_figures(c,e,branch,dest)
            plot_window_profiles(w,FIF_PRIMARY,dest,strategy)

def select_windows(quality,data,strategy):
    """Complete phases: all valid complete windows. Matched: same valid indices
    in every session, within prefix ending at shortest complete phase duration.
    All phases must pass the QC threshold in every session; report omissions.
    """
    ids=[s["id"] for s in SESSIONS]
    rows=[]; audits=[]
    for ph in map(phase,PHASES):
        d=data[data.phase==ph].set_index("session_id")
        if set(d.index)!=set(ids): raise ValueError(f"{ph}: phase absent from inventory.")
        n_by_sid={sid:int(d.loc[sid,"duration_s"]//WINDOW_SECONDS) for sid in ids}
        shortest=min(n_by_sid.values())
        accepted={}
        denominators={}
        for sid in ids:
            q=quality[(quality.phase==ph)&(quality.session_id==sid)&quality.accepted]
            n=shortest if strategy=="matched_duration" else n_by_sid[sid]
            denominators[sid]=n
            accepted[sid]=set(int(i) for i in q.window_index if 0<=i<n)
        common=set.intersection(*accepted.values()) if strategy=="matched_duration" else None
        keep={sid:common if common is not None else accepted[sid] for sid in ids}
        passed=all(denominators[sid]>0 and len(keep[sid])>=MIN_WINDOWS and
                   len(keep[sid])/denominators[sid]>=MIN_WINDOW_FRACTION for sid in ids)
        for sid in ids:
            cond=d.loc[sid,"condition"]; n=denominators[sid]
            audits.append(dict(session_id=sid,condition=cond,phase=ph,analysis=strategy,
                original_duration_s=d.loc[sid,"duration_s"],comparison_prefix_s=n*WINDOW_SECONDS,
                complete_candidate_windows=n,valid_windows=len(accepted[sid]),
                retained_windows=len(keep[sid]) if passed else 0,
                retained_fraction=len(keep[sid])/n if n else 0,
                phase_included=passed))
            if passed:
                rows.extend(dict(session_id=sid,condition=cond,phase=ph,window_index=i)
                            for i in sorted(keep[sid]))
    return pd.DataFrame(rows,columns=KEY+["window_index"]),pd.DataFrame(audits)

def spatial_figures(c,e,branch,dest):
    import mne
    info=mne.create_info(CHANNELS,250,"eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    for name,d,keys,val in [("channel",c,["phase","band","channel"],"power"),
                             ("edge",e,["phase","method","band","channel_a","channel_b"],"value")]:
        pre=d[d.condition=="Pre"].groupby(keys)[val].agg(["mean","count"]).reset_index()
        p=d[d.condition=="Post"].merge(pre,on=keys,how="inner",validate="many_to_one")
        # Do not silently use fewer historical surgeries for an edge/channel map.
        expected_pre=len([s for s in SESSIONS if s["condition"]=="Pre"])
        p.loc[p["count"]!=expected_pre,"mean"]=np.nan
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
                if not np.isfinite(matrices[2]).any(): continue
                fig,axs=plt.subplots(1,3,figsize=(14,4.7))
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

def plot_window_profiles(w,features,dest,strategy):
    folder=dest/"window_profiles"; folder.mkdir(exist_ok=True)
    for ph,group in w.groupby("phase"):
        for feature in features:
            if feature not in group: continue
            fig,ax=plt.subplots(figsize=(8,4))
            for (sid,cond),g in group.groupby(["session_id","condition"]):
                g=g.sort_values("window_index")
                # Insert gaps for rejected windows; do not interpolate missing data.
                g=g.set_index("window_index").reindex(range(int(g.window_index.max())+1))
                x=(g.index.to_numpy()+.5)*WINDOW_SECONDS/60 if strategy=="matched_duration" else g.phase_fraction*100
                ax.plot(x,g[feature],".-",alpha=.8,label=sid,color="#536e8a" if cond=="Pre" else "#d07a36")
            ax.set_xlabel("Elapsed phase time (min)" if strategy=="matched_duration" else "Relative phase completion (%)"); ax.set_ylabel(feature); ax.set_title(ph)
            ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(folder/f"{slug(ph)}_{slug(feature)}.png",dpi=140); plt.close(fig)

def main():
    validate_sessions()
    import mne
    import mne_connectivity
    import scipy
    out=OUTPUT_DIR / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    config=dict(sessions=SESSIONS,phase_aliases=PHASE_ALIASES,phases=PHASES,
        analyses=ANALYSES,run_csd=RUN_CSD,window_seconds=WINDOW_SECONDS,
        epoch_seconds=EPOCH_SECONDS,epochs_per_window=EPOCHS_PER_WINDOW,
        min_window_fraction=MIN_WINDOW_FRACTION,min_windows=MIN_WINDOWS,
        bands=BANDS,connectivity_bands=CONNECTIVITY_BANDS,channels=CHANNELS,
        versions=dict(mne=mne.__version__,mne_connectivity=mne_connectivity.__version__,
                      scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__))
    (out/"configuration.json").write_text(json.dumps(config,default=str,indent=2),encoding="utf-8")
    (out/"interpretation.txt").write_text(
        "EEG exclusively recomputed from cleaned FIF event files. No old feature workbooks are loaded. "
        "All complete windows are eligible in common_phases; matched_duration uses the same accepted window indices "
        "across every surgery inside the shortest complete phase prefix. Partial trailing windows are excluded. "
        "Every accepted window uses the same number of 5 s epochs, preserving BAD annotation rejection. "
        "Power ratios are calculated per window then averaged within each surgery-phase. "
        "Relative power denominator is the 1–40 Hz integral, not the sum of overlapping bands. "
        "CAR18 and CSD18 use the same standard_1020 geometry, have different units and separate results. No physiological features or resting normalization "
        "are recoverable from EEG-only FIFs. QC failures are recorded; no imputation. "
        "PCA is exploratory, trained on PRE only; no epoch-level treatment tests or causal inference. "
        "Identical feature extraction does not establish identical prior artifact cleaning.\n",encoding="utf-8")
    data=discover_fif(out)
    extract_fif(data,out)
    print(f"Completed: {out}")

if __name__=="__main__":
    main()
