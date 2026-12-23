import numpy as np
import pandas as pd

import os
import matplotlib.pyplot as plt

import mne
from mne_icalabel import label_components
from mne.preprocessing import ICA, corrmap, create_ecg_epochs, create_eog_epochs
from mne.viz import plot_topomap
from mne.channels import Layout
from mne import create_info
from mne.channels import find_ch_adjacency
from mne.channels import find_layout, make_eeg_layout
from mne.annotations import Annotations
from mne import events_from_annotations
from mne.time_frequency import tfr_array_morlet
from mne.datasets import ssvep

from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import KBinsDiscretizer

from scipy.signal import correlate
from scipy.signal import welch
from scipy.signal import find_peaks, peak_prominences
import scipy.stats as stats
from scipy.stats import iqr
from scipy.stats import zscore
import scipy.sparse

from collections import defaultdict

from datetime import datetime
from datetime import timedelta

from math import sqrt
from autoreject import AutoReject
from pyprep.find_noisy_channels import NoisyChannels

from pathlib import Path
from copy import deepcopy
from scipy.integrate import simpson

import warnings
from mne_connectivity import spectral_connectivity_epochs
import seaborn as sns


from replicate_eeg_topomaps_v2 import export_all_topomap_figures

# =============== SESSION CONFIGURATION (EDIT FOR EACH SESSION) ===============
# Change this folder when processing a different recording session.
SESSION_DIR = Path(r"C:\Users\msedo\Documents\Power Your Brain\STIM_2_15_12_2026")
# A separate directory prevents overwriting results from the previous script.
# Reference event: 0 = eyes closed; 1 = eyes open in the current spreadsheet.
# The eyes-closed interval has NO physiology in the supplied session.
# Use 1 only as an explicitly documented alternative reference for exploration.
# For the original closed-eyes reference, change to 0; unavailable crossings stay NaN.
BASELINE_EVENT_IDX = 1

# None = assume final annotated event continues to the end of the EEG.
# Set a known true duration in seconds if the final task ended earlier (e.g. 10.0).
FINAL_EVENT_DURATION_SECONDS = None

# This CSV is nominally sampled every second. Adjust for other acquisition systems.
PHYS_EXPECTED_STEP_SECONDS = 1.0
PHYS_MAX_GAP_SECONDS = 1.5
MIN_BASELINE_SAMPLES = 2
# Exploratory quality rule, not a validated clinical threshold. A separate
# threshold for the reference means sparse baseline data cannot produce alerts.
MIN_BASELINE_COVERAGE = 0.80
MIN_EVENT_COVERAGE_FOR_MULTIVARIATE = 0.80
MIN_EVENT_VALID_SAMPLES_FOR_MULTIVARIATE = 2
# For surgeon recordings, HR <= 0 is an invalid measurement, not true HR.
INVALIDATE_NONPOSITIVE_HR = True

# The supplied session has matching clock labels, interpreted as UTC by the
# original code. Do not shift timestamps unless device clock settings are verified.


# Discover session inputs (one CSV, two EDF files and one events XLSX).
# Set explicit filenames here ONLY if a session contains multiple candidates.
def _find_one(pattern, description):
    matches = sorted(p for p in SESSION_DIR.glob(pattern) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {description} in {SESSION_DIR}, found "
            f"{len(matches)}: {[p.name for p in matches]}. "
            "Keep one matching file or select the correct file in this configuration block."
        )
    return matches[0]

PARAM_CSV = _find_one('ParameterData.csv', 'physiology CSV')
# Exceptional STIM_2 session: the filenames are reversed relative to their roles.
# main.edf is the short baseline; baseline.edf is the long surgical recording.
BASELINE_EDF_FILE = SESSION_DIR / 'main.edf'
EDF_FILE = SESSION_DIR / 'baseline.edf'
EVENT_SHEET = 0
EVENT_HEADER_ROW = 0
BASELINE_FINAL_DURATION_SECONDS = None  # None: until end of baseline EDF
PHYS_DUPLICATE_POLICY = 'median'  # Review exported conflicting rows
BASELINE_FIRST_EVENT_ONSET_SECONDS = 0.0  # Confirm against baseline EEG
BASELINE_PHYS_CLOCK_OFFSET_SECONDS = 0.0  # Excel clock to physiology clock
for edf in (BASELINE_EDF_FILE, EDF_FILE):
    if not edf.is_file():
        raise FileNotFoundError(f'Configure the exact EDF filename: {edf}')
if BASELINE_EDF_FILE.resolve() == EDF_FILE.resolve():
    raise ValueError('Baseline and main EDF must be different files.')
EVENTS_XLSX = _find_one('*.xlsx', 'event spreadsheet')
OUTPUT_ROOT = SESSION_DIR / 'Outputs_Neurohoop_Physio_Two_EDF'
ICA_DIR = OUTPUT_ROOT / 'ICA'
EVENT_SEGMENTS_DIR = OUTPUT_ROOT / 'Event_segments'
RESULTS_DIR = OUTPUT_ROOT / 'Results'
TOPO_DIR = RESULTS_DIR / 'Spectral_Topomaps'
WPLI_DIR = RESULTS_DIR / 'Coherence_Results_wPLI2'
COHERENCE_DIR = RESULTS_DIR / 'Coherence_Results'
EVENT_ANALYSIS_DIR = RESULTS_DIR / 'event_analysis_results'
for folder in (ICA_DIR, EVENT_SEGMENTS_DIR, RESULTS_DIR, TOPO_DIR,
               WPLI_DIR, COHERENCE_DIR, EVENT_ANALYSIS_DIR):
    folder.mkdir(parents=True, exist_ok=True)
# ============================================================================

plt.close("all")

# ======================= Definition of frequency bands =======================

bands = {
    "Delta": (1, 4),
    "Theta": (4.25, 8),
    "Alpha": (8.25, 13),
    "Low Alpha": (8.25, 10),
    "High Alpha": (10.25, 13),
    "Beta": (13.25, 30),
    "Low Beta": (13.25, 20),
    "High Beta": (20.25, 30),
    "Gamma": (30.25, 40),
}    

# bands = {
#     "Delta": (0.5, 4),
#     "Theta": (4.25, 8),
#     "Alpha": (8.25, 13),
#     "Beta": (13.25, 30),
#     "Gamma": (30.25, 45)
# }   


# ================================ Loading Data ==============================
# -------------------------  Physiological Data ------------------------------

PHYS_COLS = ['HR(bpm)', 'SpO2(%)', 'PI(%)', 'RR(rpm)', 'PR(bpm)']


def load_physiology_csv(path):
    """Read the device CSV, preserving missingness and recording quality."""
    # The supplied text export is UTF-16 LE with BOM. Also support normal UTF-8 CSVs.
    with open(path, 'rb') as f:
        bom = f.read(4)
    encoding = 'utf-16' if bom.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    frame = pd.read_csv(path, encoding=encoding)
    frame.columns = frame.columns.str.strip()
    missing = set(['Time'] + PHYS_COLS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing physiology columns: {sorted(missing)}")
    frame['Time'] = pd.to_datetime(frame['Time'], utc=True, errors='coerce')
    original_rows = len(frame)
    invalid_ts = int(frame['Time'].isna().sum())
    frame = frame.dropna(subset=['Time']).copy()
    for col in PHYS_COLS:
        frame[col] = np.asarray(
            pd.to_numeric(frame[col].to_numpy(dtype=object), errors='coerce'),
            dtype=np.float64
        )
    frame[PHYS_COLS] = frame[PHYS_COLS].replace([np.inf, -np.inf], np.nan)
    nonpositive_hr = int((frame['HR(bpm)'] <= 0).sum())
    if INVALIDATE_NONPOSITIVE_HR:
        frame.loc[frame['HR(bpm)'] <= 0, 'HR(bpm)'] = np.nan

    frame = frame.sort_values('Time', kind='stable')
    duplicate_rows = frame.loc[frame.duplicated('Time', keep=False)].copy()
    n_duplicates = int(frame.duplicated('Time').sum())
    if not duplicate_rows.empty:
        duplicate_rows.to_csv(RESULTS_DIR / 'physiology_duplicate_rows.csv', index=False)
        conflicts = duplicate_rows.groupby('Time')[PHYS_COLS].nunique(dropna=False)
        conflicting_times = conflicts.index[(conflicts > 1).any(axis=1)]
        if len(conflicting_times):
            duplicate_rows.loc[duplicate_rows['Time'].isin(conflicting_times)].to_csv(
                RESULTS_DIR / 'physiology_conflicting_rows.csv', index=False)
            if PHYS_DUPLICATE_POLICY != 'median':
                raise ValueError('Conflicting physiology timestamps: inspect exported rows; '
                                 'set PHYS_DUPLICATE_POLICY to median only if justified.')
            warnings.warn(f'Aggregating {len(conflicting_times)} conflicting timestamps by median.')
            frame = frame.groupby('Time', as_index=False)[PHYS_COLS].median()
    frame = frame.drop_duplicates('Time', keep='first').reset_index(drop=True)
    if frame.empty:
        raise ValueError('No valid physiology timestamps in the CSV.')
    print(f'Physiology: {original_rows} original rows; {invalid_ts} invalid timestamps; '
          f'{n_duplicates} duplicate rows consolidated; '
          f'{nonpositive_hr} non-positive HR readings found '
          f'(invalidated={INVALIDATE_NONPOSITIVE_HR}).')
    print('Physiology timestamp range:', frame['Time'].min(), frame['Time'].max())
    print('Numeric measurements retained:', frame[PHYS_COLS].count().to_dict())
    return frame


param_df = load_physiology_csv(PARAM_CSV)

# -------------------------  EEG Data ------------------------------

edf_path = EDF_FILE

raw = mne.io.read_raw_edf(edf_path, preload=True)

prueba = os.path.basename(os.path.dirname(raw.filenames[0]))

# Print basic info
print(raw.info)

# =============================== Setup =======================================

# ------------------------- EEG Channel Setup -------------------------------

channels = raw.info['ch_names'][:20]

first_20_chs = raw.ch_names[:20]
raw.pick(first_20_chs)

# Your custom names for channels 1–20 (in order)
new_names = [
    'P8', 'T8', 'F8', 'F4', 'C4', 'P4',
    'EOG2 (FP2)', 'EOG1 (FP1)',
    'Fz', 'Cz', 'O1', 'Oz', 'O2',
    'Pz', 'P3', 'C3', 'F3', 'F7', 'T7', 'P7'
]

# Get current channel names (just the first 20 you want to rename)
original_names = raw.ch_names[:20]

# Create a mapping: old name → new name
rename_dict = dict(zip(original_names, new_names))

# Apply renaming
raw.rename_channels(rename_dict)

n_channels = len(raw.ch_names[:20])

sfreq = raw.info['sfreq']


# -------------------- Annotations from Events Excel File ---------------------

# Read the common event sheet. First two rows belong to baseline EDF.
df = pd.read_excel(EVENTS_XLSX, sheet_name=EVENT_SHEET, header=EVENT_HEADER_ROW)
df.columns = [' '.join(str(c).replace('\ufeff', '').split()).lower() for c in df.columns]
df = df.rename(columns={'evento':'Evento', 'eventos':'Evento', 'event':'Evento',
                        'events':'Evento', 'hora 1':'Hora 1', 'hora1':'Hora 1',
                        'hora':'Hora 1', 'time':'Hora 1', 'timestamp':'Hora 1'})
if df.columns.duplicated().any() or not {'Evento','Hora 1'}.issubset(df.columns):
    raise ValueError(f'Check EVENT_SHEET / EVENT_HEADER_ROW. Columns: {df.columns.tolist()}')
df = df.dropna(subset=['Evento','Hora 1'], how='all').reset_index(drop=True)
if len(df) < 3 or df[['Evento','Hora 1']].isna().any().any():
    raise ValueError('Expected two baseline rows followed by surgical rows, with no missing labels/times.')
description_list = df['Evento'].astype(str).str.strip().tolist()
if len(set(description_list)) != len(description_list):
    raise ValueError('Event labels must be unique.')

baseline_raw = mne.io.read_raw_edf(BASELINE_EDF_FILE, preload=True)
if baseline_raw.ch_names[:20] != original_names or len(baseline_raw.ch_names) < 20:
    raise ValueError('Baseline EDF channel order differs from main EDF; verify acquisition mapping.')
baseline_raw.pick(baseline_raw.ch_names[:20])
baseline_raw.rename_channels(rename_dict)

def recording_start(recording):
    value = recording.info['meas_date']
    if value is None:
        raise ValueError('EDF measurement date is missing.')
    return pd.Timestamp(value).tz_convert('UTC') if pd.Timestamp(value).tzinfo else pd.Timestamp(value).tz_localize('UTC')

# Report both actual EDF time ranges before validating any annotations.
print('\n========== EDF ASSIGNMENT CHECK ==========')
for role, recording, rows in (
    ('BASELINE', baseline_raw, df.iloc[:2]),
    ('SURGERY', raw, df.iloc[2:]),
):
    start = recording_start(recording)
    length = recording.n_times / recording.info['sfreq']
    end = start + pd.Timedelta(seconds=length)
    print(f'{role}: {recording.filenames[0]}')
    print(f'  Start: {start}; end (exclusive): {end}; duration: {length:.3f} s')
    print(rows[['Evento', 'Hora 1']].to_string(index=False))
if baseline_raw.n_times / baseline_raw.info['sfreq'] >= raw.n_times / raw.info['sfreq']:
    raise ValueError('STIM_2 assignment check: baseline must be shorter than surgery. '
                     'Check BASELINE_EDF_FILE and EDF_FILE.')

def annotate_recording(recording, rows, final_duration, relative_first_onset=None):
    start = recording_start(recording)
    length = recording.n_times / recording.info['sfreq']
    onsets = []
    event_stamps = []
    for _, row in rows.iterrows():
        event_label = row['Evento']
        value = row['Hora 1']
        # Time-only cells are resolved against the EDF date, including midnight.
        from datetime import time
        if isinstance(value, time) or (isinstance(value, str) and ':' in value and len(value.strip()) <= 15):
            t = value if isinstance(value, time) else time.fromisoformat(value.strip())
            base = start.normalize() + pd.Timedelta(hours=t.hour, minutes=t.minute,
                         seconds=t.second, microseconds=t.microsecond)
            if relative_first_onset is not None:
                if event_stamps and base < event_stamps[-1]:
                    base += pd.Timedelta(days=1)
                event_stamps.append(base)
                onsets.append(float(relative_first_onset) + (base-event_stamps[0]).total_seconds())
                continue
            candidates = [(base + pd.Timedelta(days=d) - start).total_seconds() for d in (-1,0,1)]
            valid = [x for x in candidates if 0 <= x < length]
            if len(valid) != 1:
                end = start + pd.Timedelta(seconds=length)
                closest = min(candidates, key=lambda x: abs(x - min(max(x, 0), length)))
                raise ValueError(
                    f"Event {event_label!r} at {value} does not uniquely fall inside "
                    f"{recording.filenames[0]}. EDF interval: [{start}, {end}); "
                    f"closest candidate onset: {closest:.3f} s; recording duration: "
                    f"{length:.3f} s. Verify annotation time, EDF clock and whether "
                    "this row is actually an end marker. No event was clipped or shifted."
                )
            onset = valid[0]
        else:
            stamp = pd.Timestamp(value)
            stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
            if relative_first_onset is not None:
                event_stamps.append(stamp)
                onsets.append(float(relative_first_onset) + (stamp-event_stamps[0]).total_seconds())
                continue
            onset = (stamp-start).total_seconds()
        if not 0 <= onset < length:
            raise ValueError(f'Event {event_label!r} at {value} outside {recording.filenames[0]}: '
                             f'EDF interval [{start}, {start + pd.Timedelta(seconds=length)}).')
        onsets.append(onset)
    if any(not np.isfinite(x) or not 0 <= x < length for x in onsets):
        raise ValueError(f'Event onsets {onsets} outside EDF duration {length:.3f} s.')
    durations = np.diff(onsets).tolist() + [length-onsets[-1] if final_duration is None else float(final_duration)]
    if any(not np.isfinite(d) or d <= 0 for d in durations) or onsets[-1]+durations[-1] > length+1e-6:
        raise ValueError('Invalid event ordering or duration within EDF.')
    annotations = mne.Annotations(onsets, durations, rows['Evento'].astype(str).str.strip().tolist())
    recording.set_annotations(annotations)
    return start, onsets, durations, event_stamps

baseline_start, baseline_onsets, baseline_durations, baseline_excel_stamps = annotate_recording(
    baseline_raw, df.iloc[:2], BASELINE_FINAL_DURATION_SECONDS,
    relative_first_onset=BASELINE_FIRST_EVENT_ONSET_SECONDS)
main_start, main_onsets, main_durations, _ = annotate_recording(
    raw, df.iloc[2:], FINAL_EVENT_DURATION_SECONDS)
meas_date = main_start.to_pydatetime()
baseline_phys_start = baseline_excel_stamps[0] + pd.Timedelta(seconds=BASELINE_PHYS_CLOCK_OFFSET_SECONDS - baseline_onsets[0])
if baseline_phys_start + pd.Timedelta(seconds=baseline_raw.n_times / baseline_raw.info['sfreq']) > main_start:
    raise ValueError('Corrected baseline physiology interval overlaps main EDF; verify clocks and durations.')
# Local EEG offsets: surgical segmentation uses only indices >= 2.
onset_list = baseline_onsets + main_onsets
duration_list = baseline_durations + main_durations
# Separate absolute-clock offsets for physiology, relative to main EDF start.
phys_onset_list = [(baseline_phys_start-main_start).total_seconds()+x for x in baseline_onsets] + main_onsets
baseline_raw.save(EVENT_SEGMENTS_DIR / 'baseline_annotated_raw.fif', overwrite=True)
pd.DataFrame({'event':description_list, 'source_edf':[BASELINE_EDF_FILE.name]*2+[EDF_FILE.name]*len(main_onsets),
              'local_onset_seconds':onset_list, 'duration_seconds':duration_list,
              'edf_clock_start':[baseline_start+pd.Timedelta(seconds=x) for x in baseline_onsets]+[main_start+pd.Timedelta(seconds=x) for x in main_onsets],
              'physiology_clock_start':[main_start+pd.Timedelta(seconds=x) for x in phys_onset_list]}).to_csv(
                  RESULTS_DIR / 'event_clock_alignment.csv', index=False)
print('Baseline EDF:', baseline_start, baseline_onsets)
print('Baseline physiology clock start:', baseline_phys_start)
print('Main EDF:', main_start, main_onsets)

# Plot (vertical lines at H:M:S points)

raw.plot(time_format='%H:%M:%S', scalings='auto')

# if your data has EOG1/EOG2 and DOES NOT already have Fp1/Fp2, rename them to Fp1/Fp2
rename_map = {}
if 'EOG1 (FP1)' in raw.ch_names and 'Fp1' not in raw.ch_names:
    rename_map['EOG1 (FP1)'] = 'Fp1'
if 'EOG2 (FP2)' in raw.ch_names and 'Fp2' not in raw.ch_names:
    rename_map['EOG2 (FP2)'] = 'Fp2'

if rename_map:
    raw.rename_channels(rename_map)

montage = mne.channels.make_standard_montage('standard_1020')
raw.set_montage(montage, on_missing='ignore')

# rename back so channels keep the Fp1 positions but keep their EOG1/EOG2 names
if rename_map:
    inv_map = {v: k for k, v in rename_map.items()}
    raw.rename_channels(inv_map)



# ---------------- Set annotations to physiological data --------------------

PHYS_STATS = ['mean', 'std', 'var', 'iqr', 'range', 'above_high', 'below_low']
PHYS_QC_SUFFIXES = ['n_valid', 'valid_fraction', 'coverage_fraction',
                    'observable_transition_seconds', 'above_high_per_valid_min',
                    'below_low_per_valid_min']
PHYS_META_COLS = ['phys_n_rows', 'phys_n_expected', 'phys_reference_event']
PHYS_FEATURE_COLS = [f'{col}_{stat}' for col in PHYS_COLS for stat in PHYS_STATS]
PHYS_QC_COLS = PHYS_META_COLS + [
    f'{col}_{suffix}' for col in PHYS_COLS for suffix in PHYS_QC_SUFFIXES
]


def expected_rows(duration):
    # Approximation appropriate for a nominal regular sampling interval.
    return max(1, int(round(duration / PHYS_EXPECTED_STEP_SECONDS)))


def coverage_fraction(n_valid, duration):
    return min(1.0, n_valid / expected_rows(duration))


def calculate_thresholds(frame, onset_list, duration_list, description_list):
    if not 0 <= BASELINE_EVENT_IDX < len(onset_list):
        raise IndexError('BASELINE_EVENT_IDX is outside the event list.')
    onset = onset_list[BASELINE_EVENT_IDX]
    duration = duration_list[BASELINE_EVENT_IDX]
    ref_name = description_list[BASELINE_EVENT_IDX]
    baseline = frame.loc[(frame['offset_sec'] >= onset) &
                         (frame['offset_sec'] < onset + duration)].copy()
    print(f'Physiology reference [{BASELINE_EVENT_IDX}]: {ref_name}; '
          f'{len(baseline)}/{expected_rows(duration)} expected rows')
    limits = {}
    records = []
    for col in PHYS_COLS:
        vals = baseline[col].dropna()
        n = len(vals)
        coverage = coverage_fraction(n, duration)
        mean = float(vals.mean()) if n else np.nan
        std = float(vals.std(ddof=1)) if n >= 2 else np.nan
        usable = (n >= MIN_BASELINE_SAMPLES and
                  coverage >= MIN_BASELINE_COVERAGE and np.isfinite(std))
        low, high = (mean - std, mean + std) if usable else (np.nan, np.nan)
        limits[col] = {'low': low, 'high': high}
        if not usable:
            print(f'WARNING: {col}: insufficient baseline coverage '
                  f'({n} values; {coverage:.1%}). Crossings remain NaN.')
        records.append({'reference_index': BASELINE_EVENT_IDX, 'reference_event': ref_name,
                        'variable': col, 'n_valid': n, 'n_expected': expected_rows(duration),
                        'coverage_fraction': coverage, 'mean': mean, 'std': std,
                        'low': low, 'high': high, 'threshold_valid': usable})
    return limits, pd.DataFrame(records)


def valid_transition_mask(values, times=None, max_gap_seconds=PHYS_MAX_GAP_SECONDS):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    if times is not None:
        times = np.asarray(times, dtype=float)
        if len(times) != len(values):
            raise ValueError('Physiology values and times must have equal length.')
        gaps = np.diff(times)
        valid &= np.isfinite(gaps) & (gaps > 0) & (gaps <= max_gap_seconds)
    return valid


def count_crossings(values, thresh, direction='up', times=None,
                    max_gap_seconds=PHYS_MAX_GAP_SECONDS):
    """Count within-event crossings only between adjacent valid samples."""
    if direction not in ('up', 'down'):
        raise ValueError("direction must be 'up' or 'down'")
    values = np.asarray(values, dtype=float)
    if not np.isfinite(thresh) or len(values) < 2:
        return np.nan
    valid = valid_transition_mask(values, times, max_gap_seconds)
    if not valid.any():
        return np.nan
    prev, curr = values[:-1], values[1:]
    crosses = ((prev <= thresh) & (curr > thresh) if direction == 'up'
               else (prev >= thresh) & (curr < thresh))
    return int(np.sum(valid & crosses))


def summarize_physiology_events(frame, onset_list, duration_list, description_list, limits):
    rows = []
    for event_index, (onset, duration, desc) in enumerate(
            zip(onset_list, duration_list, description_list)):
        event_phys = frame.loc[(frame['offset_sec'] >= onset) &
                               (frame['offset_sec'] < onset + duration)]
        times = event_phys['offset_sec'].to_numpy(dtype=float)
        n_rows = len(event_phys)
        row = {'Event': desc, 'Time_on_task (min)': duration/60,
               'phys_n_rows': n_rows, 'phys_n_expected': expected_rows(duration),
               'phys_reference_event': description_list[BASELINE_EVENT_IDX]}
        for col in PHYS_COLS:
            v = event_phys[col].to_numpy(dtype=float)
            good = v[np.isfinite(v)]
            n = len(good)
            low, high = limits[col]['low'], limits[col]['high']
            up = count_crossings(v, high, 'up', times)
            down = count_crossings(v, low, 'down', times)
            # Valid transition time excludes missing intervals and timestamp gaps.
            transition_seconds = float(np.diff(times)[valid_transition_mask(v, times)].sum())
            row.update({
                f'{col}_mean': float(good.mean()) if n else np.nan,
                f'{col}_std': float(good.std(ddof=0)) if n else np.nan,
                f'{col}_var': float(good.var(ddof=0)) if n else np.nan,
                f'{col}_iqr': float(np.percentile(good, 75) - np.percentile(good, 25)) if n else np.nan,
                f'{col}_range': float(np.ptp(good)) if n else np.nan,
                f'{col}_above_high': up, f'{col}_below_low': down,
                f'{col}_n_valid': n,
                f'{col}_valid_fraction': n/n_rows if n_rows else np.nan,
                f'{col}_coverage_fraction': coverage_fraction(n, duration),
                f'{col}_observable_transition_seconds': transition_seconds,
                f'{col}_above_high_per_valid_min': up*60/transition_seconds if transition_seconds > 0 else np.nan,
                f'{col}_below_low_per_valid_min': down*60/transition_seconds if transition_seconds > 0 else np.nan,
            })
            print(f'Event {event_index}: {desc}, {col}, rows={n_rows}, '
                  f'valid={n}, expected={expected_rows(duration)}, '
                  f'coverage={coverage_fraction(n, duration):.1%}, '
                  f'crossings=({up}, {down})')
        rows.append(row)
    return pd.DataFrame(rows).set_index('Event')


def select_supported_analysis_features(frame):
    """Exclude identifiers/QC metadata; mark under-supported physiology as NaN.

    The exported descriptive table keeps all observed values. This function
    applies a configurable quality gate only to statistical analyses.
    """
    num = frame.select_dtypes(include=[np.number]).copy()
    num = num.drop(columns=['event_index', 'n_channels', 'n_epochs'] + PHYS_QC_COLS,
                   errors='ignore').replace([np.inf, -np.inf], np.nan)
    for col in PHYS_COLS:
        coverage_col, count_col = f'{col}_coverage_fraction', f'{col}_n_valid'
        if coverage_col not in frame or count_col not in frame:
            continue
        supported = ((frame[coverage_col] >= MIN_EVENT_COVERAGE_FOR_MULTIVARIATE) &
                     (frame[count_col] >= MIN_EVENT_VALID_SAMPLES_FOR_MULTIVARIATE))
        for stat in PHYS_STATS:
            name = f'{col}_{stat}'
            if name in num:
                num.loc[~supported, name] = np.nan
    return num


# Keep physiology only inside either real EDF recording, not the gap.
recording_duration = raw.n_times / raw.info['sfreq']
param_df['offset_sec'] = (param_df['Time'] - main_start).dt.total_seconds()
baseline_offset = (baseline_phys_start-main_start).total_seconds()
baseline_end = baseline_offset + baseline_raw.n_times / baseline_raw.info['sfreq']
t = param_df['offset_sec']
param_df = param_df.loc[((t >= baseline_offset) & (t < baseline_end)) |
                        ((t >= 0) & (t < recording_duration))].reset_index(drop=True)
if param_df.empty:
    warnings.warn('No physiology overlaps either EDF. Check device clocks.')
limits, baseline_thresholds_df = calculate_thresholds(
    param_df, phys_onset_list, duration_list, description_list)
print(limits)
baseline_thresholds_df.to_csv(RESULTS_DIR / 'physiology_baseline_thresholds.csv', index=False)
df_summary = summarize_physiology_events(
    param_df, phys_onset_list, duration_list, description_list, limits)
# This full table also includes the two pre-surgical events.
df_summary.to_csv(RESULTS_DIR / 'physiology_event_summary.csv')
df_summary[['Time_on_task (min)'] + PHYS_QC_COLS].to_csv(
    RESULTS_DIR / 'physiology_event_quality.csv')
pd.set_option('display.max_columns', None)
print(df_summary.round(2))

# Physiological correlation matrix: exclude quality-monitoring metadata.
df_corr = select_supported_analysis_features(df_summary)
corr_matrix = df_corr.corr(method='pearson', min_periods=3)
corr_matrix.to_csv(RESULTS_DIR / 'physiology_correlation_matrix.csv')
plt.figure(figsize=(16, 12))
if corr_matrix.notna().any(axis=None):
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                center=0, vmin=-1, vmax=1, linewidths=0.5)
else:
    plt.text(.5, .5, 'Insufficient valid physiological data', ha='center',
             va='center', transform=plt.gca().transAxes)
plt.title('Correlation Matrix of Physiological Summary Variables')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'physiology_correlation_matrix.png', dpi=200)
plt.show()

event_order = df_summary.index.tolist()
event_x = np.arange(len(event_order))
param_names = PHYS_COLS


def wrap_labels(labels, width=18):
    return ['\n'.join([str(label)[i:i+width] for i in range(0, len(str(label)), width)])
            for label in labels]


wrapped_labels = wrap_labels(event_order)
# Plot descriptive means computed from observed (not interpolated) values.
# An x marker highlights values below the configured coverage threshold.
fig, ax = plt.subplots(figsize=(16, 7))
for col in param_names:
    values = df_summary[f'{col}_mean'].to_numpy(dtype=float)
    line, = ax.plot(event_x, values, marker='o', label=col)
    low_quality = ((df_summary[f'{col}_coverage_fraction'] < MIN_EVENT_COVERAGE_FOR_MULTIVARIATE) |
                   (df_summary[f'{col}_n_valid'] < MIN_EVENT_VALID_SAMPLES_FOR_MULTIVARIATE))
    low_quality = low_quality.to_numpy() & np.isfinite(values)
    ax.scatter(event_x[low_quality], values[low_quality], marker='x', s=80,
               color=line.get_color(), zorder=5)
ax.set_xticks(event_x, wrapped_labels, rotation=30, ha='right')
ax.set_ylabel('Mean Value (original units)')
ax.set_xlabel('Event')
ax.set_title('Mean Physiological Parameters per Event (× marks low coverage)')
ax.legend(loc='best')
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'physiology_means.png', dpi=200)
plt.show()

# Threshold crossings: NaN is deliberately not plotted as zero.
# Rates are exported too, but do not enter the PCA with the raw counts.
fig, ax = plt.subplots(figsize=(16, 7))
any_crossings = False
for col in param_names:
    above = df_summary[f'{col}_above_high'].to_numpy(dtype=float)
    below = df_summary[f'{col}_below_low'].to_numpy(dtype=float)
    any_crossings |= bool(np.isfinite(above).any() or np.isfinite(below).any())
    ax.plot(event_x, above, marker='o', label=f'{col} Above (Positive)')
    ax.plot(event_x, -below, marker='x', label=f'{col} Below (Negative)')
if not any_crossings:
    ax.text(.5, .6, 'No valid threshold crossings can be evaluated',
            ha='center', va='center', transform=ax.transAxes)
ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_xticks(event_x, wrapped_labels, rotation=30, ha='right')
ax.set_ylabel('Threshold Crossings')
ax.set_xlabel('Event')
ax.set_title(f'Number of Threshold Crossings per Event | reference: {description_list[BASELINE_EVENT_IDX]}')
ax.legend(loc='best')
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'physiology_threshold_crossings.png', dpi=200)
plt.show()

# Availability heatmap: relative to the expected samples over the full event
# (not merely the rows that happened to be recorded).
fig, ax = plt.subplots(figsize=(10, max(4, len(event_order)*.55)))
coverage = df_summary[[f'{col}_coverage_fraction' for col in PHYS_COLS]] * 100
coverage.columns = PHYS_COLS
sns.heatmap(coverage, annot=True, fmt='.1f', vmin=0, vmax=100, cmap='RdYlGn',
            cbar_kws={'label': 'Valid coverage (%)'}, ax=ax)
ax.set_title('Physiological data coverage per event')
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'physiology_data_coverage.png', dpi=200)
plt.show()


# ======================== EEG Pre-processing (Neurohoop) =====================
# Adapted from Neurohoop_reader_ASR_specparam_alpha_robust.
# CCV has task timestamps and continuous-Raw consumers, so never remove samples
# from the surgical timeline. The two frontal channels are treated as scalp EEG
# with Fp1/Fp2 positions, as in the original CCV ICA. Verify this with acquisition.
PREPROCESS_SFREQ = 250.0
PREPROCESS_EPOCH_SECONDS = 4.0
PREPROCESS_OVERLAP_SECONDS = 2.0
APPLY_CAR = True
MANUAL_BAD_CHANNELS = []
AR_FIT_FRACTION = 0.25
MIN_SEGMENT_SECONDS = 15 * 60
EOG_PROXY_CHANNEL = 'EOG1 (FP1)'
# Component bands from Neurohoop; not the CCV downstream analysis bands.
ICA_BANDS = {
    'Delta': (0.5, 4), 'Theta': (4.25, 8), 'Alpha': (8.25, 13),
    'Alpha 1': (8.25, 10), 'Alpha 2': (10.25, 13), 'Beta': (13, 30),
    'Beta 1': (13.25, 20), 'Beta 2': (20.25, 29.25),
    'Gamma 1': (35, 45), 'Gamma 2': (55, 80),
}

# Keep the existing montage, names, original event annotations and all channels.
raw_preprocessed = raw.copy()
raw_preprocessed.set_channel_types({ch: 'eeg' for ch in raw_preprocessed.ch_names})
unknown_bads = set(MANUAL_BAD_CHANNELS) - set(raw_preprocessed.ch_names)
if unknown_bads:
    raise ValueError(f'Unknown manual bad channels: {unknown_bads}')
raw_preprocessed.info['bads'] = sorted(set(raw_preprocessed.info['bads']) | set(MANUAL_BAD_CHANNELS))

# PyPREP BEFORE CAR: use the same deviation + RANSAC criteria as Neurohoop.
# Do not crop 120 seconds: CCV needs its baseline and absolute event timing.
nd = NoisyChannels(raw_preprocessed, do_detrend=True, random_state=100,
                   ransac=True, correlation=True, reject_by_annotation='omit')
nd.find_all_bads(channel_wise=True)
for method_name, chs in nd.get_bads(as_dict=True).items():
    print(f'{method_name}: {chs}')
# Flat/NaN channels cannot safely enter filtering or ICA. Include them explicitly.
bad_channels = sorted(set(raw_preprocessed.info['bads']) |
                      set(nd.bad_by_deviation) | set(nd.bad_by_ransac) |
                      set(nd.bad_by_flat) | set(nd.bad_by_nan))
raw_preprocessed.info['bads'] = bad_channels
print('Global bad channels:', bad_channels)
pd.DataFrame({'channel': raw_preprocessed.ch_names,
              'global_bad': [ch in bad_channels for ch in raw_preprocessed.ch_names]}).to_csv(
    ICA_DIR / 'global_bad_channels.csv', index=False)
if len(raw_preprocessed.ch_names) - len(bad_channels) < 5:
    raise RuntimeError('Too few good scalp channels for RANSAC/ICA/AutoReject.')

# Neurohoop uses 1–100 Hz and notches at 30, 50 and 100 Hz.
# Adapt to original Nyquist if needed; downstream CCV gamma extends to 40 Hz.
nyquist = raw_preprocessed.info['sfreq'] / 2
h_freq = min(100.0, nyquist * 0.90)
if h_freq < max(hi for _, hi in bands.values()):
    raise ValueError('Original sampling rate is too low for the CCV frequency bands.')
good_picks = [ch for ch in raw_preprocessed.ch_names if ch not in bad_channels]
raw_preprocessed.filter(1.0, h_freq, picks=good_picks, fir_design='firwin')
notches = [(f, w) for f, w in [(30., .5), (50., 1.), (100., 1.)]
           if f <= h_freq and f + w / 2 + 1 < nyquist]
if notches:
    raw_preprocessed.notch_filter([f for f, _ in notches],
                                 notch_widths=np.array([w for _, w in notches]),
                                 picks=good_picks)
if APPLY_CAR:
    raw_preprocessed.set_eeg_reference('average', projection=False)
# Bad channels will be replaced by spatial interpolation after ICA/AutoReject.
# Zero their data before resampling so NaNs/Infs cannot propagate in FFTs.
if bad_channels:
    raw_preprocessed._data[[raw_preprocessed.ch_names.index(ch) for ch in bad_channels]] = 0.
raw_preprocessed.resample(PREPROCESS_SFREQ)


def fit_autoreject(epochs):
    """Use first quarter for fitting, as Neurohoop, unless too short for CV."""
    n = len(epochs)
    if n < 2:
        raise RuntimeError('Fewer than two usable epochs for AutoReject.')
    n_fit = min(n, max(min(10, n), int(n * AR_FIT_FRACTION)))
    n_good = len(mne.pick_types(epochs.info, eeg=True, exclude='bads'))
    ar = AutoReject(n_interpolate=[i for i in [1, 2, 3, 4] if i < n_good],
                    random_state=100, n_jobs=1, cv=min(10, n_fit))
    ar.fit(epochs[:n_fit])
    return ar


def component_summary_and_exclusions(ica, epochs):
    """Neurohoop custom ICLabel/EOG rules; use actual ICA channel order."""
    ic_labels = label_components(epochs, ica, method='iclabel')
    labels = ic_labels['labels']
    proba = np.asarray(ic_labels['y_pred_proba'])
    confs = proba if proba.ndim == 1 else proba.max(axis=1)
    # Fp1 proxy in Neurohoop corresponds to EOG1 (FP1) in CCV.
    candidates = [ch for ch in [EOG_PROXY_CHANNEL, 'EOG2 (FP2)']
                  if ch in ica.ch_names]
    if candidates:
        eog_idx, scores = ica.find_bads_eog(
            epochs, ch_name=candidates[0], threshold=0.7,
            l_freq=1, h_freq=10, measure='correlation')
    else:
        print('WARNING: no good frontal proxy for EOG correlation; ICLabel rules only.')
        eog_idx, scores = [], np.full(ica.n_components_, np.nan)
    excluded = set(eog_idx)
    scores = np.asarray(scores)
    sources = ica.get_sources(epochs).get_data()
    psds, freqs = mne.time_frequency.psd_array_welch(
        sources, sfreq=epochs.info['sfreq'], fmin=0.5, fmax=30,
        n_per_seg=sources.shape[-1], average='mean', verbose=False)
    mean_psds = psds.mean(axis=0)
    weights = ica.get_components()
    rows = []
    for i, label in enumerate(labels):
        power = mean_psds[i]
        dom = float(freqs[np.argmax(power)])
        band_powers = {}
        for band, (lo, hi) in ICA_BANDS.items():
            mask = (freqs >= lo) & (freqs <= hi)
            band_powers[band] = round(float(np.trapezoid(power[mask], freqs[mask])), 4)
        max_band = max(band_powers, key=band_powers.get)
        top_idx = np.argsort(np.abs(weights[:, i]))[-3:][::-1]
        top = [ica.ch_names[j] for j in top_idx]
        frontal = top[0].startswith(('Fp', 'AF', 'F', 'EOG'))
        conf = float(confs[i])
        if ((label == 'eye blink' and conf > .4 and dom < 4 and
             max_band == 'Delta' and frontal) or
            (label == 'muscle artifact' and conf > .3) or
            (label in ('channel noise', 'line noise') and conf > .5)):
            excluded.add(i)
        rows.append({'Component': i, 'Predicted Label': label, 'Confidence': conf,
                     'Peak-to-Peak (AU)': np.ptp(sources[:, i, :], axis=1).mean(),
                     'Dominant Frequency (Hz)': dom, 'Max Power Band': max_band,
                     'Top Channels': ', '.join(top), 'Max Channel': top[0],
                     'EOG Score': float(scores[i]), 'EOG Candidate': i in eog_idx,
                     'Excluded': i in excluded,
                     **{f'{k} Power': v for k, v in band_powers.items()}})
    return pd.DataFrame(rows), sorted(excluded)


def annotate_uncovered(raw_obj, covered):
    """Mark samples not represented in any retained post-ICA epoch."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~covered, False].astype(int)))
    fs = raw_obj.info['sfreq']
    for lo, hi in edges.reshape(-1, 2):
        # Annotations stored on Raw include first_time when orig_time is set.
        raw_obj.annotations.append(raw_obj.first_time + lo / fs, (hi - lo) / fs,
                                   'BAD_autoreject_uncovered')


def clean_segment_neurohoop(segment, seg_num):
    # Same filtered/CAR/resampled data in both Neurohoop branches.
    epochs_analysis = mne.make_fixed_length_epochs(
        segment, duration=PREPROCESS_EPOCH_SECONDS,
        overlap=PREPROCESS_OVERLAP_SECONDS, preload=True, reject_by_annotation=True)
    epochs_ica = epochs_analysis.copy()
    ar_pre = fit_autoreject(epochs_ica)
    log_pre = ar_pre.get_reject_log(epochs_ica)
    # First AutoReject pass: reject only, no local interpolation before ICA.
    training = epochs_ica[~log_pre.bad_epochs].copy()
    if len(training) < 2:
        raise RuntimeError(f'Segment {seg_num}: insufficient retained ICA training epochs.')
    ica = ICA(method='infomax', fit_params=dict(extended=True), random_state=99)
    ica.fit(training)
    summary, excluded = component_summary_and_exclusions(ica, training)
    ica.exclude = excluded
    if len(excluded) == ica.n_components_:
        raise RuntimeError(f'Segment {seg_num}: all ICA components classified as artifacts.')
    summary.to_csv(ICA_DIR / f'segment_{seg_num:03d}_components.csv', index=False)
    ica.save(ICA_DIR / f'segment_{seg_num:03d}-ica.fif', overwrite=True)
    # Apply ICA to ALL analysis epochs, not just the first-pass retained epochs.
    clean_epochs = ica.apply(epochs_analysis.copy(), exclude=excluded)
    ar_post = fit_autoreject(clean_epochs)
    retained, log_post = ar_post.transform(clean_epochs, return_log=True)
    if not len(retained):
        raise RuntimeError(f'Segment {seg_num}: no retained post-ICA epochs.')
    # Global interpolation after local AutoReject, as in Neurohoop.
    if retained.info['bads']:
        retained.interpolate_bads(reset_bads=True)
    retained.save(ICA_DIR / f'segment_{seg_num:03d}-epo.fif', overwrite=True)
    np.savez_compressed(ICA_DIR / f'segment_{seg_num:03d}_reject_logs.npz',
                        event_samples=epochs_analysis.events[:, 0],
                        pre_bad_epochs=log_pre.bad_epochs, pre_labels=log_pre.labels,
                        post_bad_epochs=log_post.bad_epochs, post_labels=log_post.labels,
                        pre_ch_names=log_pre.ch_names, post_ch_names=log_post.ch_names)

    # CCV adapter: reconstruct a continuous timeline by averaging overlapping
    # retained, locally repaired windows. No deletion, concatenation or time shift.
    # Uncovered samples are marked BAD and must never be used in analysis.
    sums = np.zeros((len(segment.ch_names), segment.n_times), dtype=float)
    counts = np.zeros(segment.n_times, dtype=np.int32)
    for event, data in zip(retained.events, retained.get_data()):
        lo = int(event[0] - segment.first_samp)
        hi = lo + data.shape[-1]
        if lo < 0 or hi > segment.n_times:
            raise RuntimeError('Epoch/sample alignment mismatch during reconstruction.')
        sums[:, lo:hi] += data
        counts[lo:hi] += 1
    covered = counts > 0
    # Keep finite ICA-cleaned/interpolated data in uncovered spans for Raw format;
    # BAD annotations exclude them from PSD/epoch calculations.
    cleaned = ica.apply(segment.copy(), exclude=excluded)
    if cleaned.info['bads']:
        cleaned.interpolate_bads(reset_bads=True)
    cleaned._data[:, covered] = sums[:, covered] / counts[covered]
    annotate_uncovered(cleaned, covered)
    qc = {'segment': seg_num, 'epochs_total': len(epochs_analysis),
          'pre_rejected': int(log_pre.bad_epochs.sum()),
          'post_rejected': int(log_post.bad_epochs.sum()),
          'post_retained': len(retained), 'ica_excluded': str(excluded),
          'covered_fraction': float(covered.mean()),
          'uncovered_seconds': float((~covered).sum() / cleaned.info['sfreq'])}
    print(qc)
    return summary, cleaned, qc


# ======================= Surgical segmentation ==============================
# Preserve original CCV event grouping (baseline events 0 and 1 are not analysed).
start_idx = 2
n_events = len(onset_list)
if n_events <= start_idx:
    raise ValueError('No surgical events after the two baseline events.')
sfreq = raw_preprocessed.info['sfreq']
# Round absolute boundaries once and use half-open sample intervals [start, stop).
event_bounds = []
for i in range(start_idx, n_events):
    lo = int(round(onset_list[i] * sfreq))
    hi = int(round((onset_list[i] + duration_list[i]) * sfreq))
    if lo < 0 or hi > raw_preprocessed.n_times or hi <= lo:
        raise ValueError(f'Event {i}: invalid EEG sample interval [{lo}, {hi}); check clock alignment.')
    if event_bounds and lo != event_bounds[-1][1]:
        raise ValueError(f'Event {i}: non-contiguous timestamps; check event spreadsheet.')
    event_bounds.append((lo, hi))
segments = []
i = 0
while i < len(event_bounds):
    j = i
    while j + 1 < len(event_bounds) and (event_bounds[j][1] - event_bounds[i][0]) / sfreq < MIN_SEGMENT_SECONDS:
        j += 1
    segments.append((i, j))
    i = j + 1
# Avoid fitting ICA to an extremely short final group: merge with preceding group.
if len(segments) > 1:
    i, j = segments[-1]
    if (event_bounds[j][1] - event_bounds[i][0]) / sfreq < 60:
        segments[-2:] = [(segments[-2][0], j)]

all_ica_summaries, all_cleaned_ica, preprocessing_qc = [], [], []
events = []
event_qc = []
for seg_num, (i, j) in enumerate(segments, 1):
    lo, hi = event_bounds[i][0], event_bounds[j][1]
    segment = raw_preprocessed.copy().crop(tmin=lo/sfreq, tmax=(hi-1)/sfreq)
    if segment.n_times != hi-lo:
        raise RuntimeError('Segment crop changed sample count.')
    summary, cleaned_raw, qc = clean_segment_neurohoop(segment, seg_num)
    all_ica_summaries.append(summary)
    all_cleaned_ica.append(cleaned_raw)
    preprocessing_qc.append(qc)
    cleaned_raw.save(EVENT_SEGMENTS_DIR / f'cleaned_seg_{seg_num:03d}_raw.fif', overwrite=True)
    for ev_idx in range(i, j+1):
        ev_lo, ev_hi = event_bounds[ev_idx]
        # Crop, rather than make a new RawArray: preserve BAD annotations and info.
        event_raw = cleaned_raw.copy().crop(tmin=(ev_lo-lo)/sfreq,
                                            tmax=(ev_hi-lo-1)/sfreq)
        if event_raw.n_times != ev_hi-ev_lo:
            raise RuntimeError('Event crop changed sample count.')
        desc = description_list[ev_idx + start_idx]
        valid = event_raw.get_data(picks=[0], reject_by_annotation='omit').shape[-1]
        event_qc.append({'event_index': ev_idx, 'event_label': desc,
                         'duration_seconds': event_raw.n_times/sfreq,
                         'usable_seconds': valid/sfreq,
                         'usable_fraction': valid/event_raw.n_times})
        events.append({'raw': event_raw, 'description': desc,
                       'duration': float(duration_list[ev_idx + start_idx]),
                       'source_segments': [(seg_num-1, ev_lo-lo, ev_hi-lo)],
                       'event_index': ev_idx})
        event_raw.save(EVENT_SEGMENTS_DIR / f'event_{ev_idx+1:03d}_raw.fif', overwrite=True)

pd.DataFrame(preprocessing_qc).to_csv(ICA_DIR / 'preprocessing_qc.csv', index=False)
pd.DataFrame(event_qc).to_csv(ICA_DIR / 'event_preprocessing_qc.csv', index=False)
# Connectivity uses 5 s epochs downstream. Fail explicitly rather than silently
# produce invalid results when an event has too little continuous usable data.
for ev in events:
    try:
        check = mne.make_fixed_length_epochs(ev['raw'], duration=5., overlap=0.,
                                             preload=True, reject_by_annotation=True)
    except ValueError as exc:
        raise RuntimeError(f"Event {ev['description']}: cannot create 5 s epochs") from exc
    if len(check) < 2:
        raise RuntimeError(f"Event {ev['description']}: fewer than two clean 5 s epochs; inspect event_preprocessing_qc.csv")

durations = duration_list[start_idx:]
descriptions = description_list[start_idx:]
original_onsets = onset_list[start_idx:]
raws = all_cleaned_ica
eeg_events = events
for e in eeg_events:
    print(e['event_index'], e['description'], e['duration'], e['source_segments'])

# External replicate_eeg_topomaps_v2 must honor BAD annotations (not supplied here).
# Export exactly SIX scalp-topography matrices, once per session.
# The returned channel-level power values are reused below without a new PSD fit.
topomap_results = export_all_topomap_figures(
    eeg_events, output_dir=TOPO_DIR, show=False
)



# ================= Spatial Laplacian / CSD sensitivity analysis ==============
# Spherical-spline surface Laplacian (MNE), not an exact replica of ANT ASA.
# Only connectivity uses CSD when enabled; original EEG/power remain unchanged.
LAPLACIAN_PREVIEW = True
USE_LAPLACIAN_FOR_CONNECTIVITY = False
LAPLACIAN_PREVIEW_EVENT = 0  # zero-based surgical event index
LAPLACIAN_SHOW = False      # PNGs always saved when preview is enabled
LAPLACIAN_DIR = RESULTS_DIR / 'Spatial_Laplacian'
LAPLACIAN_EXCLUDE = ['EOG1 (FP1)', 'EOG2 (FP2)']


def spatial_laplacian(event_raw):
    scalp = event_raw.copy().pick([
        ch for ch in event_raw.ch_names if ch not in LAPLACIAN_EXCLUDE
    ])
    if scalp.info['bads']:
        raise ValueError('Resolve bad channels before computing CSD.')
    csd = mne.preprocessing.compute_current_source_density(
        scalp, sphere='auto', lambda2=1e-5, stiffness=4,
        n_legendre_terms=50, copy=True)
    # CSD has units V/m² and MNE marks its channels as type csd.
    return scalp, csd


def plot_laplacian_comparison(before, after, label):
    fs = before.info['sfreq']
    # Find the first clean five-second window, preserving BAD annotations.
    ep = mne.make_fixed_length_epochs(before, duration=5., overlap=0.,
                                      preload=True, reject_by_annotation=True,
                                      verbose=False)
    if not len(ep):
        raise ValueError('No clean five-second window for Laplacian preview.')
    start = int(ep.events[0, 0] - before.first_samp)
    stop = start + ep.get_data().shape[-1]
    a = before.get_data(start=start, stop=stop) * 1e6
    b = after.get_data(start=start, stop=stop) * 1e6
    t = np.arange(a.shape[1]) / fs + start / fs
    channels = [ch for ch in ['F3', 'F4', 'Cz', 'P3', 'P4', 'Oz']
                if ch in before.ch_names]
    fig, axes = plt.subplots(len(channels), 2, figsize=(13, 9),
                             sharex=True, squeeze=False)
    for i, ch in enumerate(channels):
        k = before.ch_names.index(ch)
        axes[i, 0].plot(t, a[k], lw=.7)
        axes[i, 1].plot(t, b[k], lw=.7)
        axes[i, 0].set_ylabel(f'{ch}\nµV')
        axes[i, 1].set_ylabel('µV/m²')
    axes[0, 0].set_title('Clean EEG (before CSD)')
    axes[0, 1].set_title('Surface Laplacian (CSD)')
    for ax in axes[-1]:
        ax.set_xlabel('Seconds from event onset')
    fig.suptitle(f'{label} | same clean window, independent amplitude scales')
    fig.tight_layout()
    fig.savefig(LAPLACIAN_DIR / 'signal_comparison.png', dpi=180)
    if LAPLACIAN_SHOW:
        plt.show()
    plt.close(fig)

    # Compare alpha-band RMS amplitude over the same clean window.
    # Welch PSD integration avoids choosing an arbitrary instantaneous sample.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, data, title, unit in zip(axes, [a, b],
                                    ['Before CSD', 'After CSD'], ['µV', 'µV/m²']):
        f, psd = welch(data, fs=fs, nperseg=int(2*fs), axis=-1)
        mask = (f >= 8.25) & (f <= 13.)
        rms = np.sqrt(simpson(psd[:, mask], x=f[mask], axis=-1))
        # Use original EEG geometry for both plots (identical channel order).
        im, _ = mne.viz.plot_topomap(rms, before.info, axes=ax,
                                     cmap='viridis', show=False)
        fig.colorbar(im, ax=ax, shrink=.75, label=unit)
        ax.set_title(title)
    fig.suptitle(f'{label} | alpha RMS amplitude (independent color scales)')
    fig.tight_layout()
    fig.savefig(LAPLACIAN_DIR / 'alpha_topomap_comparison.png', dpi=180)
    if LAPLACIAN_SHOW:
        plt.show()
    plt.close(fig)


if LAPLACIAN_PREVIEW or USE_LAPLACIAN_FOR_CONNECTIVITY:
    LAPLACIAN_DIR.mkdir(parents=True, exist_ok=True)
    if LAPLACIAN_PREVIEW:
        preview = events[LAPLACIAN_PREVIEW_EVENT]
        before, after = spatial_laplacian(preview['raw'])
        plot_laplacian_comparison(before, after, preview['description'])
        del before, after
    if USE_LAPLACIAN_FOR_CONNECTIVITY:
        for ev in events:
            _, ev['raw_csd'] = spatial_laplacian(ev['raw'])

# =============================================================================

#=============================================================================
# ============================  CONNECTIVITY  ================================
# ============================================================================

eog_channels = ['EOG1 (FP1)', 'EOG2 (FP2)']


EPOCH_DURATION = 5.0  # seconds
ALL_EVENT_RESULTS = []  # will collect per-event connectivity results
event_band_rows = []    # collect per-event x band average coherence (lower triangle)


#=============================================================================
# wPLI connectivity
# ============================================================================

def compute_stage_connectivity_summary(epochs, sfreq, fmin, fmax, method="wpli2_debiased"):
    n_chan = len(epochs.ch_names)
    if n_chan < 2:
        return np.nan, None

    # unique pairs only (lower triangle indices)
    idx = np.tril_indices(n_chan, k=-1)

    conn = spectral_connectivity_epochs(
        epochs,                  # pass Epochs object (recommended)
        method=method,           # "wpli2_debiased" or "imcoh"
        indices=idx,             # compute only unique pairs
        sfreq=sfreq,
        mode="multitaper",
        fmin=fmin,
        fmax=fmax,
        faverage=True,
        n_jobs=1
    )

    # shape: (n_connections, 1) because faverage=True and one band
    vals = conn.get_data()
    vals = np.squeeze(vals)

    # For imcoh, values can be signed; use abs for magnitude summaries
    avg_pairs = float(np.nanmean(np.abs(vals)))

    # Optional: reconstruct a symmetric matrix for plotting
    mat = np.full((n_chan, n_chan), np.nan, dtype=float)
    mat[idx] = vals
    mat[(idx[1], idx[0])] = vals  # mirror

    # Diagonal handling:
    # coherence: diag=1.0
    # wpli2_debiased / wpli / imcoh: better to set diag=0 or NaN
    np.fill_diagonal(mat, 0.0)

    return avg_pairs, mat


for seg_idx, ev in enumerate(events, start=1):
    raw_obj = ev.get('raw_csd' if USE_LAPLACIAN_FOR_CONNECTIVITY else 'raw')
    if raw_obj is None:
        print(f"Event {seg_idx}: no raw found, skipping")
        continue

    raw_seg = raw_obj.copy()
    seg_ch_names = raw_seg.ch_names.copy()
    eeg_names = [ch for ch in seg_ch_names if ch not in eog_channels]
    n_chan = len(eeg_names)
    if n_chan == 0:
        print(f"Event {seg_idx}: no EEG channels found, skipping")
        continue

    desc = ev.get('description', f'event_{seg_idx}')
    dur = ev.get('duration', f'event_{seg_idx}')
    print(f"\nEvent {seg_idx}: {desc} — computing connectivity on {n_chan} channels")

    data_seg = raw_seg.copy().pick(eeg_names)
    sfreq = data_seg.info['sfreq']

    epochs = mne.make_fixed_length_epochs(
        data_seg, duration=EPOCH_DURATION, overlap=0.0,
        preload=True, reject_by_annotation=True
    )

    # IMPORTANT: reset per-event dict here
    per_band_matrices = {}

    for band_name, (fmin, fmax) in bands.items():
        avg_val, mat = compute_stage_connectivity_summary(
            epochs=epochs,
            sfreq=sfreq,
            fmin=fmin,
            fmax=fmax,
            method="wpli2_debiased"
        )
        # store a copy of the matrix to avoid any accidental mutation later
        per_band_matrices[band_name] = None if mat is None else mat.copy()

    # IMPORTANT: append INSIDE the event loop
    ALL_EVENT_RESULTS.append({
        "event_index": seg_idx,
        "event_label": desc,
        "eeg_names": eeg_names,
        "connectivity": per_band_matrices
    })

print(f"Stored {len(ALL_EVENT_RESULTS)} events.")


def plot_all_events_connectivity(all_event_results,
                                 bands_order=None,
                                 vmin=0.0,
                                 vmax=1.0,
                                 cmap="viridis",
                                 mask_upper=True,
                                 show=True,
                                 save_dir=None,
                                 dpi=300):
    """
    all_event_results: list of dicts with keys:
      - 'event_index'
      - 'event_label'
      - 'eeg_names'
      - 'connectivity' : dict band_name -> (n_chan x n_chan) matrix (dense, symmetric)
    bands_order: list of band names to enforce a consistent order
    mask_upper: if True, show only lower triangle (unique pairs) in the heatmap
    """

    if not all_event_results:
        raise RuntimeError("No event results to plot.")

    if bands_order is None:
        bands_order = list(all_event_results[0]["connectivity"].keys())

    for evt in all_event_results:
        event_label = evt["event_label"]
        eeg_names = evt["eeg_names"]
        n_chan = len(eeg_names)

        n_bands = len(bands_order)
        fig_w = max(3, 3 * n_bands)
        fig_h = max(3, 3)
        fig, axes = plt.subplots(1, n_bands, figsize=(fig_w, fig_h), squeeze=False)
        axes = axes.ravel()

        for j, band in enumerate(bands_order):
            ax = axes[j]
            mat = evt["connectivity"].get(band, None)

            if mat is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center")
                ax.set_axis_off()
                continue

            mat = np.asarray(mat)

            # Optional masking: display only lower triangle
            mask = None
            if mask_upper:
                mask = np.triu(np.ones_like(mat, dtype=bool), k=1)

            sns.heatmap(
                mat,
                ax=ax,
                xticklabels=eeg_names,
                yticklabels=eeg_names,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                square=True,
                cbar=True if j == n_bands - 1 else False,  # colorbar only on last plot
                mask=mask,
                linewidths=0.2
            )

            ax.set_title(band, fontsize=10)

            # Tidy tick labels
            plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
            plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)

        fig.suptitle(event_label, fontsize=12)
        fig.tight_layout(rect=[0, 0, 0.90, 0.95])

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            fname = os.path.join(save_dir, f"connectivity_event_{evt['event_index']}.png")
            fig.savefig(fname, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

plot_all_events_connectivity(
    ALL_EVENT_RESULTS,
    bands_order=list(bands.keys()),
    vmin=0.0,
    vmax=1.0,
    cmap="viridis",
    mask_upper=True,                 # shows only the lower triangle
    show=True,
    save_dir=WPLI_DIR
)


#=============================================================================
# Coherence connectivity
# ============================================================================


def avg_lower_triangle(matrix, exclude_diagonal=True):
    """
    Compute the average of the lower triangle (unique pairs) of a square matrix.

    Parameters
    - matrix: 2D square array-like (n_channels x n_channels)
    - exclude_diagonal: if True, exclude the diagonal when averaging

    Returns
    - float average of absolute values of the lower-triangle entries, or np.nan
      if there are no valid (finite) entries to average.
    """
    mat = np.asarray(matrix)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("avg_lower_triangle expects a square 2D array")
    n = mat.shape[0]
    if n < 2:
        return np.nan

    if exclude_diagonal:
        idx = np.tril_indices(n, k=-1)
    else:
        idx = np.tril_indices(n, k=0)

    vals = mat[idx]
    # keep finite values only
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        return np.nan
    vals = vals[finite_mask]
    # coherence should be real and non-negative; be defensive and take absolute
    vals = np.abs(vals)
    if vals.size == 0:
        return np.nan
    return float(np.nanmean(vals))


# 1) Compute & store connectivity per event and per band
for seg_idx, ev in enumerate(events, start=1):
    raw_obj = ev.get('raw_csd' if USE_LAPLACIAN_FOR_CONNECTIVITY else 'raw')
    if raw_obj is None:
        print(f"Event {seg_idx}: no raw found, skipping")
        continue

    raw_seg = raw_obj.copy()
    seg_ch_names = raw_seg.ch_names.copy()
    eeg_names = [ch for ch in seg_ch_names if ch not in eog_channels]
    n_chan = len(eeg_names)
    if n_chan == 0:
        print(f"Event {seg_idx}: no EEG channels found, skipping")
        continue

    desc = ev.get('description', f'event_{seg_idx}')
    print(f"\nEvent {seg_idx}: {desc} — computing connectivity on {n_chan} channels")

    # pick channels (preserve order in eeg_names)
    data_seg = raw_seg.copy().pick(eeg_names)
    sfreq = data_seg.info['sfreq']

    # Make fixed-length epochs (non-overlapping)
    epochs = mne.make_fixed_length_epochs(data_seg, duration=EPOCH_DURATION, overlap=0.0, preload=True, reject_by_annotation=True)
    if len(epochs) == 0:
        print(f"  Event {seg_idx}: no {EPOCH_DURATION}s epochs created (data too short), skipping")
        continue

    data_epochs = epochs.get_data()  # shape: (n_epochs, n_channels, n_times)
    print(f"  Created {data_epochs.shape[0]} epochs x {data_epochs.shape[1]} channels x {data_epochs.shape[2]} samples")

    # Compute connectivity for each band and store dense matrices
    per_band_matrices = {}
    per_band_freqs = {}
    for band_name, (fmin, fmax) in bands.items():
        try:
            conn = spectral_connectivity_epochs(
                data_epochs,
                method='coh',
                sfreq=sfreq,
                mode='multitaper',  
                fmin=fmin,
                fmax=fmax,
                faverage=True,       # average within the band -> returns single-frequency slice
                n_jobs=1
            )
        except Exception:
            # Try alternate mode (some installs don't accept multitaper)
            try:
                conn = spectral_connectivity_epochs(
                    data_epochs,
                    method='coh',
                    sfreq=sfreq,
                    mode='fourier',
                    fmin=fmin,
                    fmax=fmax,
                    faverage=True,
                    n_jobs=1
                )
            except Exception as exc2:
                raise RuntimeError(f"spectral_connectivity_epochs failed for band {band_name} in event {seg_idx}: {exc2}") from exc2


        # After get_data()
        dense = conn.get_data(output='dense')
        # Squeeze 3D to 2D if needed
        if dense.ndim == 3 and dense.shape[2] == 1:
            dense2d = dense[:, :, 0]
        elif dense.ndim == 2:
            dense2d = dense
        else:
            raise RuntimeError(f"Unexpected shape {dense.shape}")
        
        # Only set diagonal!
        np.fill_diagonal(dense2d, 1.0)
        
        print("Dense2D min:", dense2d.min(), "max:", dense2d.max(), "mean:", dense2d.mean())
        print("Sample:", dense2d[:5, :5])

        per_band_matrices[band_name] = dense2d
        # store freqs if available on object
        per_band_freqs[band_name] = getattr(conn, "freqs") if hasattr(conn, "freqs") else None

        print(f"  {band_name}: stored connectivity matrix shape {per_band_matrices[band_name].shape}")
        print(f"Band {band_name}, Event {desc}: min={dense2d.min():.3f}, max={dense2d.max():.3f}, mean={dense2d.mean():.3f}")
        print("Matrix sample (first 5 rows):\n", np.around(dense2d[:5, :5], 3))
    
    # ---------------------------
    # Compute average coherence per band using the lower triangle
    # ---------------------------
    n_epochs = data_epochs.shape[0]
    for band_name, mat in per_band_matrices.items():
        try:
            avg = avg_lower_triangle(mat, exclude_diagonal=True)
        except Exception:
            avg = np.nan
        event_band_rows.append({
            "event_index": seg_idx,
            "event_label": desc,
            "conn_band": f"conn_{band_name}",
            "avg_coherence_lower_triangle": avg,
            "n_channels": n_chan,
            "n_epochs": n_epochs
        })

    # append event-level results to global list
    ALL_EVENT_RESULTS.append({
        "event_index": seg_idx,
        "event_label": desc,
        "eeg_names": eeg_names,
        "connectivity": per_band_matrices,
        "freqs": per_band_freqs
    })

print(f"\nDone computing connectivity for {len(ALL_EVENT_RESULTS)} events.")

# Build DataFrames from collected averages
df_long = pd.DataFrame(event_band_rows)  # one row per event x band
if not df_long.empty:
    df_wide = df_long.pivot_table(
        index=["event_index", "event_label", "n_channels", "n_epochs"],
        columns="conn_band",
        values="avg_coherence_lower_triangle"
    ).reset_index()
    df_wide.columns.name = None
else:
    df_wide = pd.DataFrame()

# Example quick prints
print("\nAverage coherence (wide format) head:")
print(df_wide.head())


save_dir=COHERENCE_DIR

# 2) Plot function: one figure per event, subplots for bands
def plot_all_events_connectivity(all_event_results, bands_order=None, vmin=0.0, vmax=1.0, cmap="viridis", show=True, save_dir=save_dir):
    """
    all_event_results: list of dicts with keys:
      - 'event_label'
      - 'eeg_names'
      - 'connectivity' : dict band_name -> (n_chan x n_chan) matrix
    bands_order: optional list of band names (if None uses keys from first event)
    """
    if len(all_event_results) == 0:
        raise RuntimeError("No event results to plot")
        
    band_names = bands_order or list(all_event_results[0]['connectivity'].keys())
    n_bands = len(band_names)
    for evt in all_event_results:
        event_label = evt['event_label']
        eeg_names = evt['eeg_names']
        n_chan = len(eeg_names)

        # build figure: one row with n_bands columns
        fig_w = max(3, 3 * n_bands)
        fig_h = max(3, 3)
        fig, axes = plt.subplots(1, n_bands, figsize=(fig_w, fig_h), squeeze=False)
        axes = axes.ravel()

        for j, band in enumerate(band_names):
            ax = axes[j]
            mat = evt['connectivity'].get(band, None)
            if mat is None:
                ax.text(0.5, 0.5, "no data", ha='center', va='center')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(band)
                continue

            # ensure 2D array
            mat = np.asarray(mat)
            if mat.ndim != 2:
                raise ValueError(f"Connectivity matrix for band {band} has unexpected shape {mat.shape}")

            # heatmap without colorbar (shared colorbar added later)
            sns.heatmap(mat, ax=ax, xticklabels=eeg_names, yticklabels=eeg_names,
                        vmin=vmin, vmax=vmax, cmap=cmap, square=True, cbar=False,
                        linewidths=0.2)

            ax.set_title(band, fontsize=10)
            if n_chan > 30:
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
                plt.setp(ax.get_yticklabels(), fontsize=7)

        # shared colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        mappable = plt.cm.ScalarMappable(cmap=cmap)
        mappable.set_clim(vmin, vmax)
        fig.colorbar(mappable, cax=cbar_ax, label='Connectivity (coherence)')

        fig.suptitle(event_label, fontsize=12)
        fig.tight_layout(rect=[0, 0, 0.90, 0.95])

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            fname = os.path.join(save_dir, f"connectivity_event_{evt['event_index']}.png")
            fig.savefig(fname, dpi=300, bbox_inches='tight')

        if show:
            plt.show()
        plt.close(fig)


# 3) plot all computed events
plot_all_events_connectivity(ALL_EVENT_RESULTS, vmin=0.0, vmax=1.0, cmap='viridis')


#=============================================================================
# ==========================  SPECTRAL ANALYSIS  =============================
# ============================================================================

def compute_psd_band_power(raw, bands, desc, n_fft = 2048):
    """Compute absolute and relative band power for each band."""
    # Compute mean PSD across epochs and channels
    fmin_all = min(b[0] for b in bands.values())
    fmax_all = max(b[1] for b in bands.values())
    psd_a = raw.compute_psd(method='welch', fmin=fmin_all, fmax=fmax_all, n_fft=n_fft, reject_by_annotation=True)
    psd_avg = psd_a.get_data()  # shape: (n_channels, n_freqs)
    freqs = psd_a.freqs

    # Total power for each channel in full freq range
    total_power = simpson(psd_avg, x=freqs, axis=1)  # shape: (n_channels,)

    abs_powers = {}
    rel_powers = {}
    label = {}

    for band, (fmin, fmax) in bands.items():
        # Find freq indices for this band
        idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
        # Simpson integration across the band for each channel
        abs_power = simpson(psd_avg[:, idx_band], x=freqs[idx_band], axis=1) 
        rel_power = abs_power / total_power
        abs_powers[band] = abs_power
        rel_powers[band] = rel_power
        label[band] = desc

    return abs_powers, rel_powers

# ===== Event-level band-power table from the SAME cached PSD as the six maps =====
# No additional spectral topomap figures or PSD computations are performed here.
rows = []
for result in topomap_results:
    for band_name in result['absolute']:
        rows.append({
            'Event': result['label'],
            'Band': band_name,
            'Absolute Power': float(np.nanmean(result['absolute'][band_name])),
            'Relative Power': float(np.nanmean(result['relative'][band_name])),
        })
power_topomap_df = pd.DataFrame(rows)
print(power_topomap_df.head())


# ==================== FREQUENCY ANALYSIS =================================

# ---------------- Time-Frequency Representation --------------------------

# ----------------- Grouping channels by region ---------------------------

def group_channels_by_region(ch_names):
    """Group EEG channels by anatomical region based on first letter."""
    region_map = {
        'F': 'Frontal',
        'P': 'Parietal',
        'T': 'Temporal',
        'O': 'Occipital',
        'C': 'Central'
    }
    grouped = {region: [] for region in region_map.values()}
    for ch in ch_names:
        if not ch or not ch[0].upper() in region_map: continue
        region = region_map[ch[0].upper()]
        grouped[region].append(ch)
    return grouped

def compute_mean_band_powers(raw, bands, desc):

    ch_regions = group_channels_by_region(raw.ch_names)
    psd_obj = raw.compute_psd(method='welch', fmin=min(b[0] for b in bands.values()),
                              fmax=max(b[1] for b in bands.values()), reject_by_annotation=True)
    psd = psd_obj.get_data()    # shape: (n_channels, n_freqs), units: V²/Hz
    freqs = psd_obj.freqs

    abs_powers = {}   # region -> band -> mean absolute power (μV²)
    rel_powers = {}   # region -> band -> mean relative power (unitless)

    for region, chs in ch_regions.items():
        if not chs: 
            abs_powers[region] = {}
            rel_powers[region] = {}
            continue

        # Get indices for channels in this region
        ch_idxs = [raw.ch_names.index(ch) for ch in chs if ch in raw.ch_names]
        if not ch_idxs:
            abs_powers[region] = {}
            rel_powers[region] = {}
            continue

        # Total regional power: sum power across all region channels and all frequencies
        # This is a scalar (μV²)
        region_psd = psd[ch_idxs]  # shape: (n_channels_in_region, n_freqs)
        region_total_power = simpson(region_psd, x=freqs, axis=1).sum() * 1e12

        abs_powers[region] = {}
        rel_powers[region] = {}

        for band, (fmin, fmax) in bands.items():
            idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
            if not np.any(idx_band):
                abs_powers[region][band] = np.nan
                rel_powers[region][band] = np.nan
                continue
            # Absolute band power: mean is average across channels in region
            region_band_power_by_ch = simpson(region_psd[:, idx_band], x=freqs[idx_band], axis=1) * 1e12
            region_band_power_total = region_band_power_by_ch.sum()  # sum across region channels

            abs_powers[region][band] = np.mean(region_band_power_by_ch)
            # Region relative power: total band power in region / total power in region
            rel_powers[region][band] = region_band_power_total / region_total_power if region_total_power > 0 else np.nan

    return abs_powers, rel_powers, desc

results = []
for i, ev in enumerate(events):
    raw = ev['raw']
    desc = ev.get('description', f'event_{i}')
    abs_powers, rel_powers, desc = compute_mean_band_powers(raw, bands, desc)
    for region in abs_powers:
        for band in bands:
            results.append({
                "Event": desc,
                "Region": region,
                "Band": band,
                "Mean Absolute Power (μV²)": abs_powers[region].get(band, np.nan),
                "Mean Regional Relative Power (%)": rel_powers[region].get(band, np.nan) * 100
            })


per_event_band_data = pd.DataFrame(results)

print(per_event_band_data.to_string(index=False))

alpha_bands = per_event_band_data[per_event_band_data['Band'] == 'Alpha']


# ====================== Theta/ Alpha ratios ===============================


output_dir_res = RESULTS_DIR
os.makedirs(output_dir_res, exist_ok=True)

results = []               # detailed per-region x band results (long)
ratios_rows = []           # one row per event with all ratios (wide)
regional_ratios_list = []  # regional ratios (one row per event)
global_ratios_list = []    # global ratios (one row per event)

for i, ev in enumerate(events):
    raw = ev['raw']
    desc = ev.get('description', f'event_{i}')

    # compute_mean_band_powers must exist in your environment:
    # it should accept (raw, bands, desc) and return (abs_powers, rel_powers, desc)
    # Where abs_powers[region][band] gives the mean absolute power (μV²) for that region and band.
    abs_powers, rel_powers, desc = compute_mean_band_powers(raw, bands, desc)

    # ---------- Regional ratios ----------
    frontal_theta = abs_powers.get("Frontal", {}).get("Theta", np.nan)
    parietal_high_alpha = abs_powers.get("Parietal", {}).get("High Alpha", np.nan)
    parietal_alpha = abs_powers.get("Parietal", {}).get("Alpha", np.nan)  # combined alpha band

    # Regional ratio using combined Alpha
    if (not np.isnan(frontal_theta)) and (not np.isnan(parietal_alpha)) and (parietal_alpha != 0):
        reg_ratio_alpha = frontal_theta / parietal_alpha
    else:
        reg_ratio_alpha = np.nan

    # Regional ratio using High Alpha
    if (not np.isnan(frontal_theta)) and (not np.isnan(parietal_high_alpha)) and (parietal_high_alpha != 0):
        reg_ratio_highalpha = frontal_theta / parietal_high_alpha
    else:
        reg_ratio_highalpha = np.nan

    regional_ratios_list.append({
        "Event": desc,
        "FrontalTheta_ParietalAlpha": reg_ratio_alpha,
        "FrontalTheta_ParietalHighAlpha": reg_ratio_highalpha
    })

    # ---------- Global ratios (via PSD integration) ----------
    fmin_all = min(b[0] for b in bands.values())
    fmax_all = max(b[1] for b in bands.values())
    psd_obj = raw.compute_psd(method='welch', fmin=fmin_all, fmax=fmax_all, reject_by_annotation=True)
    psd = psd_obj.get_data()    # (n_channels, n_freqs)
    freqs = psd_obj.freqs

    mean_abs = {}
    for band_name, (fmin, fmax) in bands.items():
        idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
        if not np.any(idx_band):
            mean_abs[band_name] = np.nan
            continue
        # integrate PSD over band for each channel, convert V^2/Hz -> V^2 by integrating, then to μV²
        band_power = simpson(psd[:, idx_band], x=freqs[idx_band], axis=1) * 1e12  # μV² per channel
        mean_abs[band_name] = np.mean(band_power)  # average across channels

    global_theta = mean_abs.get("Theta", np.nan)
    global_high_alpha = mean_abs.get("High Alpha", np.nan)
    global_alpha = mean_abs.get("Alpha", np.nan)  # combined alpha

    # Global ratio using combined Alpha
    if (not np.isnan(global_theta)) and (not np.isnan(global_alpha)) and (global_alpha != 0):
        glob_ratio_alpha = global_theta / global_alpha
    else:
        glob_ratio_alpha = np.nan

    # Global ratio using High Alpha
    if (not np.isnan(global_theta)) and (not np.isnan(global_high_alpha)) and (global_high_alpha != 0):
        glob_ratio_highalpha = global_theta / global_high_alpha
    else:
        glob_ratio_highalpha = np.nan

    global_ratios_list.append({
        "Event": desc,
        "GlobalTheta_Alpha": glob_ratio_alpha,
        "GlobalTheta_HighAlpha": glob_ratio_highalpha
    })

    # ---------- Detailed per-region x band results (long) ----------
    for region in abs_powers:
        # record every band value present in bands dict
        for band in bands.keys():
            abs_val = abs_powers[region].get(band, np.nan)
            rel_val = rel_powers[region].get(band, np.nan) if rel_powers is not None else np.nan
            results.append({
                "Event": desc,
                "Region": region,
                "Band": band,
                "Mean Absolute Power (μV²)": abs_val,
                "Mean Relative Power (%)": (rel_val * 100) if (not np.isnan(rel_val)) else np.nan
            })

    # ---------- Single-row wide ratios summary ----------
    ratios_rows.append({
        "Event": desc,
        "FrontalTheta_ParietalAlpha": reg_ratio_alpha,
        "FrontalTheta_ParietalHighAlpha": reg_ratio_highalpha,
        "GlobalTheta_Alpha": glob_ratio_alpha,
        "GlobalTheta_HighAlpha": glob_ratio_highalpha
    })

# ---------- Build DataFrames ----------
df = pd.DataFrame(results)                      # detailed region x band table (long)
regional_ratio_df = pd.DataFrame(regional_ratios_list)   # regional ratios (one row per event)
global_ratio_df = pd.DataFrame(global_ratios_list)       # global ratios (one row per event)
ratios_summary_df = pd.DataFrame(ratios_rows)            # wide ratios summary (one row per event with all ratios)

# Normalize key column name to match your other dfs
df = df.rename(columns={"Event": "event_label"})
regional_ratio_df = regional_ratio_df.rename(columns={"Event": "event_label"})
global_ratio_df = global_ratio_df.rename(columns={"Event": "event_label"})
ratios_summary_df = ratios_summary_df.rename(columns={"Event": "event_label"})

# Save summary files
df.to_excel(RESULTS_DIR / "band_powers_by_region_with_alpha_and_highalpha.xlsx", index=False)
ratios_summary_df.to_excel(os.path.join(output_dir_res, "ratios_summary_wide_alpha_and_highalpha.xlsx"), index=False)
regional_ratio_df.to_excel(os.path.join(output_dir_res, "regional_theta_parietal_alpha_ratios.xlsx"), index=False)
global_ratio_df.to_excel(os.path.join(output_dir_res, "global_theta_alpha_ratios.xlsx"), index=False)

# Quick preview
print("Detailed band-power table (head):")
print(df.head())
print("\nRatios summary (head):")
print(ratios_summary_df.head())


# ================================ GLOBAL SUMMARY TABLE ========================================

# Preserve original Event and Band order when pivoting power_topomap_df
# Minimal change to your existing code.

import pandas as pd

# ensure working with strings to avoid dtype mismatches
power_topomap_df['Event'] = power_topomap_df['Event'].astype(str)
power_topomap_df['Band']  = power_topomap_df['Band'].astype(str)

# capture the original order of first occurrence (preserves the order seen in the long DF)
event_order = power_topomap_df['Event'].drop_duplicates().tolist()
band_order  = power_topomap_df['Band'].drop_duplicates().tolist()




# pivot as before
power_abs = power_topomap_df.pivot(index="Event", columns="Band", values="Absolute Power")

# reindex rows and columns to the original order
power_abs = power_abs.reindex(index=event_order, columns=band_order)

# rename columns (keeps the band order you had in the long DF)
power_abs.columns = [f"Absolute_{band}" for band in power_abs.columns]

# Example: if you also want relative power and then combine, do the same reindexing there
power_rel = power_topomap_df.pivot(index="Event", columns="Band", values="Relative Power")
power_rel = power_rel.reindex(index=event_order, columns=band_order)
power_rel.columns = [f"Relative_{band}" for band in power_rel.columns]

# combine into wide power dataframe
power_wide = pd.concat([power_abs, power_rel], axis=1).reset_index().rename(columns={"Event": "event_label"})

# sanity check: event order matches original
assert power_wide['event_label'].tolist() == event_order, "Event order not preserved"

# 2) build desired conn column names in that order
desired_conn_cols = [f"conn_{b}" for b in band_order]

# 3) pick only those conn columns that actually exist in df_wide (defensive)
existing_conn_cols = [c for c in desired_conn_cols if c in df_wide.columns]

# 4) define meta columns to keep at the front (only include those present)
meta_cols = [c for c in ["event_index", "event_label", "n_channels", "n_epochs"] if c in df_wide.columns]

# 5) remaining columns (preserve their current order)
remaining = [c for c in df_wide.columns if c not in meta_cols + existing_conn_cols]

# 6) final column order: meta -> conn (in band_order) -> remaining
final_cols = meta_cols + existing_conn_cols + remaining

# 7) reindex dataframe columns
df_wide = df_wide.reindex(columns=final_cols)


if existing_conn_cols:
    seq = [c.replace("conn_", "") for c in existing_conn_cols]
    assert seq == [b for b in band_order if f"conn_{b}" in existing_conn_cols], "Conn columns not in expected band order"


# Merge with connectivity dataframe (df_wide) on event_label
# keep df_wide order (simple)
global_df = pd.merge(df_wide, power_wide, on="event_label", how="left", validate="one_to_one")

# Inspect and save
print(global_df.head())


# Drop the first two rows from df_summary before creating event_label and merging.
# Minimal change to your existing pipeline.

# If df_summary already has 'Event' as a column this is a no-op; if 'Event' is the index it becomes a column.
if df_summary.index.name == "Event" or "Event" not in df_summary.columns:
    df_summary = df_summary.reset_index()

# Drop the first two event rows (ignore them) and reset the index
df_summary = df_summary.iloc[2:].reset_index(drop=True)

# Now safely create the string key used for merging
df_summary["event_label"] = df_summary["Event"].astype(str).str.strip()

# Now, before merging, ensure global_df has the same key column and type/format:
if 'event_label' not in global_df.columns:
    if 'Event' in global_df.columns:
        global_df = global_df.rename(columns={'Event': 'event_label'})
    else:
        global_df = global_df.reset_index().rename(columns={global_df.columns[0]: 'event_label'})

global_df['event_label'] = global_df['event_label'].astype(str).str.strip()

# Finally, the simple merge (left merge keeps all rows from global_df)
merged_df = global_df.merge(df_summary, on='event_label', how='left')

print(merged_df)
# merged_df.to_csv("global_with_summary.csv", index=False)

# drop 'Event' if present (no error if it's missing)
merged_df = merged_df.drop(columns=['Event','n_channels','n_epochs'], errors='ignore')


import unicodedata

# 1) Ensure ratios_summary_df has an 'event_label' column
if "event_label" not in ratios_summary_df.columns:
    if "Event" in ratios_summary_df.columns:
        ratios_summary_df = ratios_summary_df.rename(columns={"Event": "event_label"})
    else:
        ratios_summary_df = ratios_summary_df.reset_index().rename(columns={ratios_summary_df.index.name or 0: "event_label"})

# 2) Ensure merged_df has an 'event_label' column (your code likely already did this)
if "event_label" not in merged_df.columns:
    if "Event" in merged_df.columns:
        merged_df = merged_df.rename(columns={"Event": "event_label"})
    else:
        merged_df = merged_df.reset_index().rename(columns={merged_df.index.name or 0: "event_label"})

# 3) Minimal normalization function: strip, lowercase, remove accents
def _norm_label(s):
    s = "" if s is None else str(s)
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))

merged_df["event_key"] = merged_df["event_label"].apply(_norm_label)
ratios_summary_df["event_key"] = ratios_summary_df["event_label"].apply(_norm_label)

# 4) Merge on the normalized key and keep all rows from merged_df
#    Drop the duplicate readable label from the right-hand side to avoid column name collisions.
right = ratios_summary_df.drop(columns=["event_label"])
merged_with_ratios = merged_df.merge(right, on="event_key", how="left", suffixes=("", "_ratios"))

# Cleanup: drop the helper key column
merged_with_ratios = merged_with_ratios.drop(columns=["event_key"])

# Keep full precision for statistical analysis; round only printed previews.
# The complete exported table retains physiology QC and missing values.

# Display with 2 decimals in notebooks (optional, affects only display)
pd.options.display.float_format = "{:.2f}".format

print(merged_with_ratios.head())

# Save if desired
merged_with_ratios.to_excel(RESULTS_DIR / "merged_df.xlsx", index=False)


num = select_supported_analysis_features(merged_df)

# Optionally drop columns you don't want to include (indices / counts)
# exclude = ["event_index", "n_channels", "n_epochs"]
# num = num.drop(columns=[c for c in exclude if c in num.columns])

# Compute correlation matrix (Pearson)
corr = num.corr()

# Plot heatmap
plt.figure(figsize=(12, 10))
mask = np.zeros_like(corr, dtype=bool)  # no mask by default
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, linewidths=.5)
plt.title("Correlation matrix across events (one row per event)")
plt.tight_layout()
plt.show()



"""
Event-level feature analysis pipeline
Reads 'merged_df.csv' (one row per chronologic event) and runs a set of
analyses to identify which variables change most per event and which
variables co-vary across events.

Produces:
 - z-score heatmap (events x variables)
 - percent-change vs previous-event table & top-K lists per event
 - PCA (scores, loadings) and PC1/PC2 trajectory plot
 - Mahalanobis distance per event and per-variable contributions
 - Correlation matrices (Pearson + Spearman) and clustermap of variables
 - CSV summary files (top-K changed variables, PCA loadings, Mahalanobis outputs)

Usage:
 - Place this file in the same folder as your merged_df.csv (or update csv_path)
 - Run: python event_analysis_full_pipeline.py
 - Outputs are saved in the 'event_analysis_results' directory.

Notes:
 - With only ~9 events, p-values will be noisy. Emphasize effect sizes (z, pct)
 - If you have per-epoch data later, repeat analyses at that level for within-event inference.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, linalg
from scipy.stats import median_abs_deviation
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ----------------- Config -----------------
out_dir = EVENT_ANALYSIS_DIR
os.makedirs(out_dir, exist_ok=True)

# plotting defaults
sns.set(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150})

# number of top features to list per event
TOP_K = 8

# Permutation test config (used if requested in code below)
PERM_N = 2000  # reduce if slow; default 2000


# ----------------- Load data -----------------
df = merged_with_ratios
# Keep original event order and labels
if "event_index" in df.columns:
    # assume event_index already in chronological order; otherwise sort by it
    df = df.sort_values("event_index").reset_index(drop=True)

stat_event_labels = df["event_label"].astype(str).tolist()

# Drop event_index to avoid it polluting numeric analysis (but keep label)
df = df.drop(columns=["event_index"], errors="ignore")

# Quality-aware selection. Do not invent values for the numerous missing HR/RR
# events. Keep all events and use only complete, varying features in this
# exploratory multivariate block. The descriptive export above keeps all data.
num = select_supported_analysis_features(df)
missing_cols = num.columns[num.isna().any()].tolist()
zero_var_cols = num.columns[(num.std(ddof=0) == 0)].tolist()
excluded_cols = sorted(set(missing_cols + zero_var_cols))
feature_selection_df = pd.DataFrame([
    {'feature': col,
     'used': col not in excluded_cols,
     'reason': ('missing_or_low_coverage' if col in missing_cols else
                'constant' if col in zero_var_cols else 'included')}
    for col in num.columns
])
feature_selection_df.to_csv(os.path.join(out_dir, 'multivariate_feature_selection.csv'), index=False)
print('Excluded features from complete-case multivariate analysis:', excluded_cols)
num = num.drop(columns=excluded_cols)
if len(num) < 2 or num.shape[1] < 2:
    raise RuntimeError('Insufficient complete, varying features for PCA/clustering. '
                       'Inspect multivariate_feature_selection.csv and physiology quality reports.')

# Optionally transform very skewed columns (comment/uncomment as needed)
# skewed_candidates = [c for c in num.columns if (num[c] > 0).all() and (num[c].skew() > 3)]
# for c in skewed_candidates:
#     num[c] = np.log1p(num[c])

# Keep a DataFrame copy for outputs
num_df = num.copy()
num_df.index = stat_event_labels  # set index for nicer output CSVs

# ----------------- Standardization -----------------
# Standard z-score (for visualization & PCA)
zscore = (num - num.mean()) / num.std(ddof=0)
zscore.index = stat_event_labels

# Robust z-score (median / MAD) - uses scipy median_abs_deviation
mad = num.apply(lambda col: median_abs_deviation(col, scale='normal'), axis=0)
robust_z = (num - num.median()) / mad.replace(0, np.nan)
robust_z.index = stat_event_labels

# Save z-score CSVs
zscore.to_csv(os.path.join(out_dir, "zscore_across_events.csv"))
robust_z.to_csv(os.path.join(out_dir, "robust_z_across_events.csv"))

# ----------------- Univariate changes -----------------
# Percent change vs previous event (chronological)
pct_vs_prev = num.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan) * 100
# First event has no previous event; a zero denominator is also undefined.
pct_vs_prev.index = stat_event_labels
pct_vs_prev.to_csv(os.path.join(out_dir, "percent_change_vs_previous.csv"))

# Absolute change vs previous
abs_vs_prev = num.diff()
abs_vs_prev.index = stat_event_labels
abs_vs_prev.to_csv(os.path.join(out_dir, "absolute_change_vs_previous.csv"))

# Change vs across-event mean (percent)
with np.errstate(divide='ignore', invalid='ignore'):
    pct_vs_mean = (num - num.mean()) / num.mean().replace({0: np.nan}) * 100
pct_vs_mean.index = stat_event_labels
pct_vs_mean.to_csv(os.path.join(out_dir, "percent_change_vs_mean.csv"))

# For each event, top-K variables by absolute percent change vs previous
topk_pct_prev = []
for idx, ev in enumerate(stat_event_labels):
    row = pct_vs_prev.iloc[idx].abs().dropna().sort_values(ascending=False).head(TOP_K)
    for rank, (var, val) in enumerate(row.items(), start=1):
        topk_pct_prev.append({"event_label": ev, "rank": rank, "variable": var, "abs_pct_change": val,
                              "signed_pct_change": pct_vs_prev.iloc[idx][var]})
topk_pct_prev_df = pd.DataFrame(topk_pct_prev)
topk_pct_prev_df.to_csv(os.path.join(out_dir, f"top{TOP_K}_pct_change_vs_prev_by_event.csv"), index=False)

# Top-K by absolute robust z
topk_robust_z = []
for idx, ev in enumerate(stat_event_labels):
    row = robust_z.iloc[idx].abs().dropna().sort_values(ascending=False).head(TOP_K)
    for rank, (var, val) in enumerate(row.items(), start=1):
        topk_robust_z.append({"event_label": ev, "rank": rank, "variable": var, "abs_robust_z": val,
                              "signed_robust_z": robust_z.iloc[idx][var]})
topk_robust_z_df = pd.DataFrame(topk_robust_z)
topk_robust_z_df.to_csv(os.path.join(out_dir, f"top{TOP_K}_robust_z_by_event.csv"), index=False)

# ----------------- Heatmap of standardized values (chronological rows) -----------------
# Reorder columns to group related features (conn_, Absolute_, Relative_, then the rest)
def grouped_col_order(cols):
    # group keys in desired order, then remaining alphabetical
    groups = ["conn_", "Absolute_", "Relative_"]
    ordered = []
    used = set()
    for g in groups:
        for c in cols:
            if c.startswith(g) and c not in used:
                ordered.append(c); used.add(c)
    # then add the rest preserving original order
    for c in cols:
        if c not in used:
            ordered.append(c); used.add(c)
    return ordered

cols_ordered = grouped_col_order(zscore.columns.tolist())

plt.figure(figsize=(14, 6))
sns.heatmap(zscore[cols_ordered], cmap="vlag", center=0, yticklabels=True, xticklabels=True)
plt.title("Z-scores (standardized) across chronological stat_event_labels")
plt.ylabel("Event")
plt.xlabel("Variables")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "zscore_heatmap.png"))
plt.close()

# ----------------- PCA (dimensionality reduction) -----------------
scaler = StandardScaler()
X = scaler.fit_transform(num)  # rows = stat_event_labels
pca = PCA(n_components=min(6, X.shape[1], X.shape[0] - 1))
scores = pca.fit_transform(X)  # event scores in PC space
loadings = pd.DataFrame(pca.components_.T, index=num.columns, columns=[f"PC{i+1}" for i in range(pca.n_components_)])
explained = pca.explained_variance_ratio_

# Save PCA results
pd.DataFrame(scores, index=stat_event_labels, columns=[f"PC{i+1}" for i in range(pca.n_components_)]).to_csv(
    os.path.join(out_dir, "pca_scores.csv"))
loadings.to_csv(os.path.join(out_dir, "pca_loadings.csv"))

# Plot PC1 time series
plt.figure(figsize=(9, 3.5))
plt.plot(stat_event_labels, scores[:, 0], marker="o", linestyle='-')
plt.xticks(rotation=45, ha='right')
plt.title(f"PC1 time series (explained {explained[0]*100:.1f}%)")
plt.ylabel("PC1 score")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "pca_pc1_timeseries.png"))
plt.close()

# PC1-PC2 trajectory (with chronological arrows)
if pca.n_components_ >= 2:
    plt.figure(figsize=(6, 6))
    plt.plot(scores[:, 0], scores[:, 1], "-o")
    for i, ev in enumerate(stat_event_labels):
        plt.text(scores[i, 0], scores[i, 1], str(i + 1), fontsize=9)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Event trajectory in PC1-PC2 space")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_trajectory_pc1_pc2.png"))
    plt.close()

# ----------------- Mahalanobis distance (multivariate deviation) -----------------
# Use standardized X for Mahalanobis (scale to unit variance)
X_for_md = X  # already standardized by StandardScaler
# With few events and many features, the ordinary inverse covariance is
# unstable or singular. Use shrinkage for the exploratory distance calculation.
from sklearn.covariance import LedoitWolf
cov_inv = LedoitWolf().fit(X_for_md).precision_

diff = X_for_md - X_for_md.mean(axis=0)
md2 = np.einsum('ij,jk,ik->i', diff, cov_inv, diff)
md2 = np.maximum(md2, 0.0)  # guard against tiny negative roundoff
md = np.sqrt(md2)
mahal_df = pd.DataFrame({"event_label": stat_event_labels, "Mahalanobis": md, "Mahalanobis_sq": md2})
mahal_df.to_csv(os.path.join(out_dir, "mahalanobis_per_event.csv"), index=False)

# Per-variable contributions to D^2 (raw and percent)
# contribution_i = (x_i - mu_i) * sum_j (S_inv[i,j] * (x_j - mu_j))
contrib = (diff @ cov_inv) * diff  # shape (n_events, n_vars)
contrib_df = pd.DataFrame(contrib, columns=num.columns, index=stat_event_labels)
contrib_df.to_csv(os.path.join(out_dir, "mahalanobis_raw_contributions.csv"))
# percent contribution (per event, normalized by md2)
with np.errstate(divide='ignore', invalid='ignore'):
    percent_contrib = contrib / md2[:, None]
percent_contrib_df = pd.DataFrame(np.nan_to_num(percent_contrib), columns=num.columns, index=stat_event_labels)
percent_contrib_df.to_csv(os.path.join(out_dir, "mahalanobis_percent_contrib.csv"))

# Plot Mahalanobis timeline
plt.figure(figsize=(9, 3.5))
plt.bar(stat_event_labels, md, color="C1")
plt.xticks(rotation=45, ha='right')
plt.title("Mahalanobis distance per event (multivariate deviation)")
plt.ylabel("Mahalanobis distance")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "mahalanobis_timeline.png"))
plt.close()

# Save top contributors for top M most-deviant stat_event_labels
M = min(4, len(stat_event_labels))
topM_events = mahal_df.sort_values("Mahalanobis", ascending=False)["event_label"].head(M).tolist()
top_mahal_contrib = []
for ev in topM_events:
    row = percent_contrib_df.loc[ev].abs().sort_values(ascending=False).head(TOP_K)
    for rank, (var, pct) in enumerate(row.items(), start=1):
        top_mahal_contrib.append({"event_label": ev, "rank": rank, "variable": var, "pct_contrib": pct * 100})
pd.DataFrame(top_mahal_contrib).to_csv(os.path.join(out_dir, "top_mahalanobis_contributors.csv"), index=False)

# ----------------- Correlations and Clustering -----------------
# Pearson correlations with p-values (robustly computed pairwise)
def corr_with_pvalues(df_numeric):
    cols = df_numeric.columns.tolist()
    n = len(cols)
    rmat = pd.DataFrame(np.nan, index=cols, columns=cols)
    pmat = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i in range(n):
        for j in range(i, n):
            a = df_numeric.iloc[:, i]
            b = df_numeric.iloc[:, j]
            mask = a.notnull() & b.notnull()
            if mask.sum() < 3:
                r = np.nan; p = np.nan
            else:
                # skip if constant on the masked values
                if a[mask].std(ddof=0) == 0 or b[mask].std(ddof=0) == 0:
                    r = np.nan; p = np.nan
                else:
                    r, p = stats.pearsonr(a[mask], b[mask])
            rmat.iloc[i, j] = r; rmat.iloc[j, i] = r
            pmat.iloc[i, j] = p; pmat.iloc[j, i] = p
    return rmat, pmat

pearson_r, pearson_p = corr_with_pvalues(num_df.reset_index(drop=True))  # use num matrix with stat_event_labels rows
pearson_r.to_csv(os.path.join(out_dir, "pearson_correlation_matrix.csv"))
pearson_p.to_csv(os.path.join(out_dir, "pearson_pvalues_matrix.csv"))

# Spearman correlation (ranks)
spearman_r = num_df.corr(method="spearman")
spearman_r.to_csv(os.path.join(out_dir, "spearman_correlation_matrix.csv"))

# Mask insignificant Pearson correlations (alpha)
alpha = 0.05
mask_insig = (pearson_p > alpha) | pearson_p.isna()

plt.figure(figsize=(12, 10))
sns.heatmap(pearson_r, mask=mask_insig, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=.5)
plt.title("Pearson correlation (insignificant p>0.05 masked)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "pearson_heatmap_masked.png"))
plt.close()

plt.figure(figsize=(12, 10))
sns.heatmap(spearman_r, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=.5)
plt.title("Spearman correlation across stat_event_labels")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "spearman_heatmap.png"))
plt.close()

# Clustermap of variables by profile across stat_event_labels (transpose: rows = variables)
# Fill any tiny NaNs by column mean (should be none)
data_for_clust = num_df.fillna(num_df.mean()).T
sns.clustermap(data_for_clust, metric='correlation', method='average', col_cluster=False, cmap="vlag", center=0,
               figsize=(10, 10), xticklabels=stat_event_labels)
plt.suptitle("Clustered variables by profile across stat_event_labels (correlation distance)", y=1.02)
plt.savefig(os.path.join(out_dir, "variables_clustermap.png"))
plt.close()

# Save top correlated pairs
pairs = []
cols = pearson_r.columns.tolist()
ncols = len(cols)
for i in range(ncols):
    for j in range(i+1, ncols):
        r = pearson_r.iloc[i, j]; p = pearson_p.iloc[i, j]
        if (pd.notna(r) and pd.notna(p)):
            pairs.append((cols[i], cols[j], r, p))
pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)
top_pairs_df = pd.DataFrame(pairs_sorted, columns=['var1','var2','pearson_r','pval']).head(50)
top_pairs_df.to_csv(os.path.join(out_dir, "top_correlated_pairs.csv"), index=False)

# ----------------- Quick plotting helpers for report -----------------
# Plot top N variables across stat_event_labels (raw values)
def plot_top_vars(var_list, fname, title=None):
    plt.figure(figsize=(10, 4))
    for v in var_list:
        if v in num_df.columns:
            plt.plot(stat_event_labels, num_df[v], marker='o', label=v)
    plt.xticks(rotation=45, ha='right')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    if title is None:
        title = "Top variables across stat_event_labels"
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname))
    plt.close()

# Example: plot top 6 variables by variance
top_by_var = num_df.var().sort_values(ascending=False).head(6).index.tolist()
plot_top_vars(top_by_var, "top6_by_variance_timeseries.png", "Top 6 variables by variance across stat_event_labels")

# Example: plot top variables for the most deviant event by Mahalanobis
most_dev = mahal_df.sort_values("Mahalanobis", ascending=False).iloc[0]["event_label"]
top_vars_most_dev = percent_contrib_df.loc[most_dev].abs().sort_values(ascending=False).head(6).index.tolist()
plot_top_vars(top_vars_most_dev, "top_vars_most_deviant_event.png", f"Top vars for event: {most_dev}")

# ----------------- Optional: permutation test for specific candidate changes ---------------
# This is expensive. Use only on a few candidate variables/stat_event_labels.
def perm_test_pct_change(col, event_idx, n_perm=PERM_N):
    """
    Permutation test: is the absolute percent change at event_idx larger than by chance?
    Shuffle event order (preserving values) and recompute percent change; get empirical p.
    """
    observed = abs(pct_vs_prev.iloc[event_idx][col])
    vals = num[col].values.copy()
    count = 0
    for _ in range(n_perm):
        np.random.shuffle(vals)
        perm_pct = np.concatenate([[0], np.diff(vals) / (vals[:-1].astype(float) + 1e-12)]) * 100
        if abs(perm_pct[event_idx]) >= observed:
            count += 1
    return (count + 1) / (n_perm + 1)

# Example usage (commented out by default):
# pval_example = perm_test_pct_change('HR(bpm)_mean', 2, n_perm=1000)
# print("Permutation p-value example:", pval_example)

# ----------------- Summary outputs -----------------
print("Analysis complete. Results saved in:", out_dir)
print("Files include: zscore heatmap, PCA outputs, Mahalanobis outputs, correlation matrices, top-K lists.")



# ============================= Median and sd plot per region frequency bands ===========================================


def group_channels_by_region(ch_names):
    """Group EEG channels by anatomical region based on first letter."""
    region_map = {
        'F': 'Frontal',
        'P': 'Parietal',
        'T': 'Temporal',
        'O': 'Occipital',
        'C': 'Central'
    }
    grouped = {region: [] for region in region_map.values()}
    for ch in ch_names:
        if not ch:
            continue
        first = ch[0].upper()
        if first in region_map:
            grouped[region_map[first]].append(ch)
    return grouped


def compute_channel_band_powers(raw, bands, method='welch', fmin=None, fmax=None):
    """
    Compute absolute band power per channel using Simpson integration over PSD.

    Returns:
      per_channel_band_power: dict band -> np.array shape (n_channels,) in μV²
      total_power: np.array shape (n_channels,) total power across fmin..fmax in μV²
      ch_names: list of channel names (same order as returned PSD)
      freqs: frequency vector from PSD object
    """
    if fmin is None:
        fmin = min(b[0] for b in bands.values())
    if fmax is None:
        fmax = max(b[1] for b in bands.values())

    # Use MNE Raw/Epochs compute_psd; adapt if your API differs
    psd_obj = raw.compute_psd(method=method, fmin=fmin, fmax=fmax, reject_by_annotation=True)
    psd = psd_obj.get_data()    # shape (n_channels, n_freqs), units V^2/Hz
    freqs = psd_obj.freqs
    ch_names = list(raw.ch_names)

    # integrate PSD to get absolute power per channel, convert to μV²
    total_power = simpson(psd, x=freqs, axis=1) * 1e12  # μV²

    per_channel_band_power = {}
    for band, (bmin, bmax) in bands.items():
        idx_band = np.logical_and(freqs >= bmin, freqs <= bmax)
        if not np.any(idx_band):
            per_channel_band_power[band] = np.full(psd.shape[0], np.nan)
            continue
        band_power = simpson(psd[:, idx_band], x=freqs[idx_band], axis=1) * 1e12  # μV²
        per_channel_band_power[band] = band_power

    return per_channel_band_power, total_power, ch_names, freqs


def _compute_stats_from_values(vals):
    """Helper: given 1D array of values, return (mean, std(ddof=1), sem) handling NaNs and small n."""
    vals = np.asarray(vals, dtype=float)
    mask = np.isfinite(vals)
    n = int(np.sum(mask))
    if n == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.nanmean(vals))
    if n > 1:
        std = float(np.nanstd(vals, ddof=1))
        sem = float(std / sqrt(n))
    else:
        # with a single value we treat std=0 and sem=0 (you may prefer np.nan instead)
        std = 0.0
        sem = 0.0
    return mean, std, sem


def aggregate_region_stats(per_channel_band_power, total_power, ch_names, bands, group_func=group_channels_by_region):
    """
    Aggregate per-channel band powers by anatomical region and compute mean/std/sem.

    Returns:
      region_band_stats: dict region -> band -> stats dict with keys:
         'values'   : np.array of per-channel absolute band power (μV²) for the region
         'mean_abs' : float mean absolute power (μV²)
         'std_abs'  : float sample std (μV²)
         'sem_abs'  : float sem (μV²)
         'mean_rel' : float mean relative power (%)  (if total_power provided)
         'std_rel'  : float std of relative (%)     (if total_power provided)
         'sem_rel'  : float sem of relative (%)     (if total_power provided)
    """
    ch_regions = group_func(ch_names)
    region_band_stats = defaultdict(dict)

    # map channel name -> index
    name_to_idx = {name: idx for idx, name in enumerate(ch_names)}

    for region, ch_list in ch_regions.items():
        # convert channel names to indices; ignore missing names
        ch_idxs = [name_to_idx[ch] for ch in ch_list if ch in name_to_idx]
        for band in bands:
            if not ch_idxs:
                region_band_stats[region][band] = {
                    'values': np.array([], dtype=float),
                    'mean_abs': np.nan, 'std_abs': np.nan, 'sem_abs': np.nan,
                    'mean_rel': np.nan, 'std_rel': np.nan, 'sem_rel': np.nan
                }
                continue
            vals = per_channel_band_power[band][ch_idxs]
            mean_abs, std_abs, sem_abs = _compute_stats_from_values(vals)

            # compute relative per-channel if total_power available
            if total_power is not None:
                total_vals = total_power[ch_idxs]
                with np.errstate(divide='ignore', invalid='ignore'):
                    rel_vals = np.where(np.isfinite(total_vals) & (total_vals != 0),
                                        (vals / total_vals) * 100.0,
                                        np.nan)
                mean_rel, std_rel, sem_rel = _compute_stats_from_values(rel_vals)
            else:
                rel_vals = np.full_like(vals, np.nan)
                mean_rel = std_rel = sem_rel = np.nan

            region_band_stats[region][band] = {
                'values': np.asarray(vals, dtype=float),
                'mean_abs': mean_abs,
                'std_abs': std_abs,
                'sem_abs': sem_abs,
                'mean_rel': mean_rel,
                'std_rel': std_rel,
                'sem_rel': sem_rel
            }

    return region_band_stats


def compute_and_group_events(events, bands, group_func=group_channels_by_region, psd_method='welch'):
    """
    Process a list of events and produce per_event_band_data plus a summary DataFrame.

    Args:
      events: list of dicts with keys:
          - 'raw': MNE Raw/Epochs object
          - 'description' (optional): string label for the event/group
      bands: dict of band definitions
    Returns:
      df: pandas.DataFrame with columns:
          Event, Region, Band, mean_abs, std_abs, sem_abs, mean_rel_%, std_rel_%, sem_rel_%
      per_event_band_data: nested dict event -> region -> band -> stats (same as aggregate_region_stats)
    """
    results = []
    per_event_band_data = {}

    for i, ev in enumerate(events):
        raw = ev['raw']
        desc = ev.get('description', f'event_{i}')
        # compute per-channel band powers
        per_channel_band_power, total_power, ch_names, freqs = compute_channel_band_powers(raw, bands, method=psd_method)
        # aggregate by region
        region_stats = aggregate_region_stats(per_channel_band_power, total_power, ch_names, bands, group_func=group_func)
        per_event_band_data[desc] = region_stats

        # build rows for dataframe
        for region, band_dict in region_stats.items():
            for band, d in band_dict.items():
                results.append({
                    'Event': desc,
                    'Region': region,
                    'Band': band,
                    'mean_abs': d['mean_abs'],
                    'std_abs': d['std_abs'],
                    'sem_abs': d['sem_abs'],
                    'mean_rel_%': d['mean_rel'],
                    'std_rel_%': d['std_rel'],
                    'sem_rel_%': d['sem_rel']
                })

    df = pd.DataFrame(results)
    col_order = ['Event', 'Region', 'Band', 'mean_abs', 'std_abs', 'sem_abs', 'mean_rel_%', 'std_rel_%', 'sem_rel_%']
    df = df[col_order]
    return df, per_event_band_data


def plot_band_powers(per_event_band_data, bands, metric='absolute',
                     region_order=None, one_row=True, figsize=None,
                     cmap='tab10', marker_cycle=None, savepath=None):
    """
    Plot mean ± SEM per-event, per-region for each band.

    - per_event_band_data: nested dict event -> region -> band -> stats (with 'mean_abs' and 'sem_abs' present)
    - bands: dict of band definitions
    - metric: 'absolute' or 'relative' (plots mean_abs/sem_abs or mean_rel/sem_rel in %)
    - one_row: if True, put all bands in one row (recommended)
    - figsize: override default figure size
    """
    events = list(per_event_band_data.keys())
    if len(events) == 0:
        raise ValueError("per_event_band_data is empty.")
    n_events = len(events)
    band_names = list(bands.keys())

    sample_event = events[0]
    regions = list(per_event_band_data[sample_event].keys())
    if region_order:
        regions = [r for r in region_order if r in regions]
    else:
        preferred = ['Total', 'Frontal', 'Central', 'Parietal', 'Temporal', 'Occipital']
        regions = [r for r in preferred if r in regions] + [r for r in regions if r not in preferred]

    n_regions = len(regions)

    # Layout decisions
    if one_row:
        n_cols = len(band_names)
        n_rows = 1
        if figsize is None:
            figsize = (26, 4.5)
    else:
        n_cols = min(3, len(band_names))
        n_rows = int(np.ceil(len(band_names) / n_cols))
        if figsize is None:
            figsize = (14, 10)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    cmap = plt.get_cmap(cmap)
    colors = [cmap(i % cmap.N) for i in range(n_events)]
    if marker_cycle is None:
        marker_cycle = ['o', 's', 'D', '^', 'v', 'P', 'X', '>', '<']
    markers = [marker_cycle[i % len(marker_cycle)] for i in range(n_events)]

    x = np.arange(n_regions)
    width = 0.6
    offsets = np.linspace(-width/2, width/2, n_events) if n_events > 1 else [0]
    marker_size = 6 if n_events <= 6 else 5
    capsize = 3

    for b_i, band in enumerate(band_names):
        ax = axes[b_i]
        for e_i, event in enumerate(events):
            means = []
            sems = []
            for region in regions:
                d = per_event_band_data[event].get(region, {}).get(band, None)
                if d is None:
                    means.append(np.nan)
                    sems.append(np.nan)
                else:
                    if metric == 'absolute':
                        means.append(d.get('mean_abs', np.nan))
                        sems.append(d.get('sem_abs', np.nan))
                    else:
                        # relative metric in percent
                        means.append(d.get('mean_rel', np.nan))
                        sems.append(d.get('sem_rel', np.nan))
            means = np.array(means, dtype=float)
            sems = np.array(sems, dtype=float)

            xi = x + offsets[e_i]
            ax.errorbar(xi, means, yerr=sems, fmt=markers[e_i], markersize=marker_size,
                        label=event if b_i == 0 else None,
                        color=colors[e_i], capsize=capsize, linestyle='None', elinewidth=1, markeredgewidth=0.6)

        ax.set_xticks(x)
        ax.set_xticklabels(regions, rotation=25, ha='right', fontsize=9)
        ylabel = "Absolute power (μV²)" if metric == 'absolute' else "Relative power (%)"
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(band_names[b_i], fontsize=12)
        ax.grid(axis='y', linestyle=':', alpha=0.35)

        # Compute sensible y-limits with small padding
        y_vals = []
        for event in events:
            for region in regions:
                d = per_event_band_data[event].get(region, {}).get(band_names[b_i], None)
                if d:
                    if metric == 'absolute':
                        m = d.get('mean_abs', np.nan)
                        s = d.get('sem_abs', np.nan)
                    else:
                        m = d.get('mean_rel', np.nan)
                        s = d.get('sem_rel', np.nan)
                    y_vals.extend([m, m + (s if np.isfinite(s) else 0), m - (s if np.isfinite(s) else 0)])
        if y_vals:
            ymin = np.nanmin(y_vals)
            ymax = np.nanmax(y_vals)
            if np.isfinite(ymin) and np.isfinite(ymax) and (ymax - ymin) > 0:
                yrange = ymax - ymin
                ax.set_ylim([max(0, ymin - 0.12 * yrange), ymax + 0.12 * yrange])

        # Thin spines
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # remove any unused axes
    for j in range(len(band_names), n_rows * n_cols):
        fig.delaxes(axes[j])

    # global legend above
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        ncol_legend = min(9, n_events)
        fig.legend(handles, labels, loc='upper center', ncol=ncol_legend,
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))

    plt.subplots_adjust(top=0.88 if not one_row else 0.82, left=0.05, right=0.98,
                        wspace=0.35 if one_row else 0.3, hspace=0.45 if not one_row else 0.3)

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Example run: compute and plot if 'events' exists in environment.
    # Replace this with your actual events list (MNE Raw/Epochs).
    try:
        events  # noqa: F821
    except NameError:
        print("No 'events' variable found in the environment. Create a list `events` and re-run:")
        print("events = [{'raw': raw0, 'description': 'event0'}, {'raw': raw1, 'description': 'event1'}, ...]")
    else:
        print("Computing band powers and aggregating by region for events...")
        df, per_event_band_data = compute_and_group_events(eeg_events, bands)
        print("Summary table:")
        pd.set_option('display.max_rows', 200)
        print(df.to_string(index=False))
        print("Plotting...")
        plot_band_powers(per_event_band_data, bands=bands, metric='absolute', one_row=True,
                         figsize=(26, 4.5), savepath='band_wide.png')






# ============== Statistical Significance evaluation =================

