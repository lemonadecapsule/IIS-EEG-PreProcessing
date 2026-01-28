# -*- coding: utf-8 -*-
import os
import re
import glob
import warnings

import numpy as np
import pandas as pd
import mne

warnings.filterwarnings("ignore")

# =========================
# 配置区
# =========================
IN_DIR = r"C:\Users\admin\Desktop\noRest\Data"
OUT_DIR = os.path.join(IN_DIR, "derivatives_clean_noica_neu4")

FILE_GLOB = "*.bdf"
RECURSIVE = False

# ---- 31 -> 123 blocks ----
START_CODE = 31
END_CODE = 123

# 中性情绪：中间4段 = 第9~12段（1-index）
MID_START_BLOCK_1INDEX = 9
MID_N_BLOCKS = 4
STRICT_BLOCKS = True   # 不够段数则报错跳过；False=尽量取到

# ---------- 预处理参数 ----------
RESAMPLE_SFREQ = 250
NOTCH_FREQ = 50
BANDPASS_L = 1.0
BANDPASS_H = 40.0
KEEP_EOG_IN_EEG = True

RENAME_DICT = {
    '1': 'Oz', '2': 'Fpz', '3': 'M2', '4': 'CPz', '5': 'M1', '6': 'FCz',
    'T9': 'CP3', 'T10': 'CP4', 'A1': 'FC3', 'A2': 'FC4',
    'P9': 'FT7', 'P10': 'FT8', 'F9': 'TP7', 'F10': 'TP8'
}

ECG_CHANNELS = ['LEAD_I', 'LEAD_II', 'LEAD_III', 'aVR', 'aVL', 'aVF', 'V1']
ECG_NAME_KEYWORDS = tuple(ECG_CHANNELS)

FORCE_STIM_CHANNEL = None


def log(msg: str):
    print(msg, flush=True)


def list_files():
    pattern = os.path.join(IN_DIR, "**", FILE_GLOB) if RECURSIVE else os.path.join(IN_DIR, FILE_GLOB)
    return sorted([f for f in glob.glob(pattern, recursive=RECURSIVE) if os.path.isfile(f)])


def safe_rename_channels(raw: mne.io.BaseRaw, rename_dict: dict):
    hit = {k: v for k, v in rename_dict.items() if k in raw.ch_names}
    if hit:
        raw.rename_channels(hit)
    return raw


def set_montage_safe(raw: mne.io.BaseRaw):
    montage = mne.channels.make_standard_montage("standard_1020")
    try:
        raw.set_montage(montage, on_missing="ignore")
    except TypeError:
        raw.set_montage(montage)
    return raw


def set_reference_safe(raw: mne.io.BaseRaw):
    if ("M1" in raw.ch_names) and ("M2" in raw.ch_names):
        raw.set_eeg_reference(["M1", "M2"], projection=False, verbose="ERROR")
        return "M1/M2"
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return "average"


def parse_int_code(desc: str):
    if desc is None:
        return None
    m = re.search(r"(-?\d+)", str(desc).strip())
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def guess_stim_channel(raw: mne.io.BaseRaw):
    if FORCE_STIM_CHANNEL and FORCE_STIM_CHANNEL in raw.ch_names:
        return FORCE_STIM_CHANNEL

    for c in ["STI 014", "Status", "TRIGGER", "Trigger", "STIM", "stim"]:
        if c in raw.ch_names:
            return c

    stim_picks = mne.pick_types(raw.info, stim=True)
    if len(stim_picks) > 0:
        return raw.ch_names[int(stim_picks[0])]

    for ch in raw.ch_names:
        if any(k in ch.lower() for k in ("status", "sti", "trigger")):
            return ch
    return None


def ensure_annotations_from_events(raw: mne.io.BaseRaw):
    if raw.annotations is not None and len(raw.annotations) > 0:
        return {"added": False, "reason": "annotations already exist"}

    stim_ch = guess_stim_channel(raw)
    if stim_ch is None:
        return {"added": False, "reason": "no stim channel found"}

    try:
        if not raw.preload:
            raw.load_data()
        events = mne.find_events(raw, stim_channel=stim_ch, shortest_event=1, verbose="ERROR")
        if events is None or len(events) == 0:
            return {"added": False, "reason": f"no events found on stim={stim_ch}"}

        sfreq = float(raw.info["sfreq"])
        onsets = events[:, 0] / sfreq
        ann = mne.Annotations(onset=onsets, duration=np.zeros(len(events)), description=[str(int(x)) for x in events[:, 2]])
        raw.set_annotations(ann)
        return {"added": True, "reason": f"created from stim events ({stim_ch})", "n_events": len(events)}
    except Exception as e:
        return {"added": False, "reason": f"event->annotation failed: {repr(e)}"}


def find_blocks_from_annotations(raw: mne.io.BaseRaw, start_code=31, end_code=123):
    ann = raw.annotations
    if ann is None or len(ann) == 0:
        return []

    order = np.argsort(ann.onset)
    onsets = ann.onset[order]
    durs = ann.duration[order] if ann.duration is not None else np.zeros(len(onsets))
    descs = ann.description[order]

    blocks = []
    in_block = False
    t_start = None

    for onset, dur, desc in zip(onsets, durs, descs):
        code = parse_int_code(desc)
        if code is None:
            continue

        if code == start_code and not in_block:
            in_block = True
            t_start = float(onset)
            continue

        if code == end_code and in_block:
            t_end = float(onset + (dur if dur is not None else 0.0))
            if t_end <= t_start:
                t_end = float(onset)
            if t_end > t_start:
                blocks.append((t_start, t_end))
            in_block = False
            t_start = None

    return blocks


def extract_middle_4_blocks(raw: mne.io.BaseRaw, start1: int, n_keep: int, strict=True):
    blocks = find_blocks_from_annotations(raw, START_CODE, END_CODE)
    need_last = start1 + n_keep - 1

    if len(blocks) < need_last:
        msg = f"Only found {len(blocks)} blocks, need at least {need_last} (to take {start1}..{need_last})."
        if strict:
            raise RuntimeError(msg)
        log("[WARN] " + msg + " Will take what is available.")
        # 尽量取到末尾
        start0 = max(0, start1 - 1)
        keep = blocks[start0:]
    else:
        start0 = start1 - 1
        keep = blocks[start0:start0 + n_keep]

    log(f"[INFO] total blocks found={len(blocks)} | keep blocks #{start1}..#{start1 + len(keep) - 1}")

    segs = []
    for i, (ts, te) in enumerate(keep, start=start1):
        segs.append(raw.copy().crop(tmin=ts, tmax=te, include_tmax=True))
        log(f"  [BLOCK #{i:02d}] {ts:.3f}s -> {te:.3f}s (dur={te-ts:.3f}s)")

    if not segs:
        raise RuntimeError("No blocks extracted.")
    out = mne.concatenate_raws(segs, on_mismatch="ignore")
    return out, {"n_found": len(blocks), "kept_range": f"{start1}..{start1 + len(keep) - 1}", "n_kept": len(keep)}


def mark_ecg_channel_types(raw: mne.io.BaseRaw):
    present = [ch for ch in ECG_CHANNELS if ch in raw.ch_names]
    if present:
        raw.set_channel_types({ch: "ecg" for ch in present})
    return present


def detect_ecg_picks(raw: mne.io.BaseRaw):
    ecg_picks = mne.pick_types(raw.info, ecg=True)
    if len(ecg_picks) > 0:
        return ecg_picks
    hits = []
    for i, ch in enumerate(raw.ch_names):
        if any(k.lower() in ch.lower() for k in ECG_NAME_KEYWORDS):
            hits.append(i)
    return np.array(hits, dtype=int)


def make_out_paths(stem: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    eeg_dir = os.path.join(OUT_DIR, "eeg")
    ecg_dir = os.path.join(OUT_DIR, "ecg")
    full_dir = os.path.join(OUT_DIR, "full")
    os.makedirs(eeg_dir, exist_ok=True)
    os.makedirs(ecg_dir, exist_ok=True)
    os.makedirs(full_dir, exist_ok=True)

    base = f"{stem}_neu4.fif"
    return {
        "full": os.path.join(full_dir, base.replace(".fif", "_full_raw.fif")),
        "eeg":  os.path.join(eeg_dir,  base.replace(".fif", "_eeg_raw.fif")),
        "ecg":  os.path.join(ecg_dir,  base.replace(".fif", "_ecg_raw.fif")),
        "eeg_clean": os.path.join(eeg_dir, base.replace(".fif", "_eeg_clean_noica_raw.fif")),
    }


def read_any_raw(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".bdf":
        return mne.io.read_raw_bdf(path, preload=True, verbose="ERROR")
    if ext == ".fif":
        return mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    if ext == ".edf":
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    raise RuntimeError(f"Unsupported file type: {ext} ({path})")


def preprocess_eeg_noica(raw_eeg: mne.io.BaseRaw):
    raw = raw_eeg.copy()
    raw = safe_rename_channels(raw, RENAME_DICT)
    raw = set_montage_safe(raw)
    ref_used = set_reference_safe(raw)
    raw.resample(sfreq=RESAMPLE_SFREQ, verbose="ERROR")
    raw.notch_filter(freqs=NOTCH_FREQ, verbose="ERROR")
    raw.filter(l_freq=BANDPASS_L, h_freq=BANDPASS_H, verbose="ERROR")
    return raw, {"ref": ref_used}


def main():
    files = list_files()
    if not files:
        log(f"[WARN] No files found under: {IN_DIR}")
        return

    log(f"[INFO] Found {len(files)} files.")
    log(f"[INFO] IN_DIR = {IN_DIR}")
    log(f"[INFO] OUT_DIR = {OUT_DIR}")

    logs = []
    ok = 0

    for fpath in files:
        base = os.path.basename(fpath)
        stem, _ = os.path.splitext(base)
        out_paths = make_out_paths(stem)

        log("\n=================================================")
        log(f"[LOAD] {fpath}")

        try:
            raw = read_any_raw(fpath)
            log(f"[INFO] sfreq={raw.info['sfreq']}Hz | nchan={raw.info['nchan']} | duration={raw.times[-1]:.3f}s")

            ann_info = ensure_annotations_from_events(raw)
            log(f"[STEP] annotations: added={ann_info.get('added')} | reason={ann_info.get('reason')}")

            # ---- NEUTRAL: middle 4 blocks (9..12) ----
            raw, info = extract_middle_4_blocks(raw, start1=MID_START_BLOCK_1INDEX, n_keep=MID_N_BLOCKS, strict=STRICT_BLOCKS)
            log(f"[STEP] extracted neutral blocks: kept={info['kept_range']} (n_kept={info['n_kept']}, total_found={info['n_found']})")

            raw.save(out_paths["full"], overwrite=True, verbose="ERROR")
            log(f"[SAVE] full: {out_paths['full']}")

            raw_split = raw.copy()
            present_ecg = mark_ecg_channel_types(raw_split)
            log(f"[STEP] ECG channels marked: {present_ecg if present_ecg else 'NONE'}")

            ecg_picks = detect_ecg_picks(raw_split)
            eeg_picks = mne.pick_types(raw_split.info, eeg=True, eog=KEEP_EOG_IN_EEG, ecg=False, stim=False, misc=False)
            if ecg_picks is not None and len(ecg_picks) > 0:
                eeg_picks = np.setdiff1d(eeg_picks, ecg_picks)

            raw_eeg = raw_split.copy().pick(eeg_picks)
            raw_eeg.save(out_paths["eeg"], overwrite=True, verbose="ERROR")
            log(f"[SAVE] eeg_raw: {out_paths['eeg']} (nchan={raw_eeg.info['nchan']})")

            if ecg_picks is not None and len(ecg_picks) > 0:
                raw_ecg = raw_split.copy().pick(ecg_picks)
                raw_ecg.save(out_paths["ecg"], overwrite=True, verbose="ERROR")
                log(f"[SAVE] ecg_raw: {out_paths['ecg']} (nchan={raw_ecg.info['nchan']})")
            else:
                log("[WARN] No ECG channel detected. Skipped ECG save.")

            eeg_clean, pp = preprocess_eeg_noica(raw_eeg)
            eeg_clean.save(out_paths["eeg_clean"], overwrite=True, verbose="ERROR")
            log(f"[SAVE] eeg_clean_noica: {out_paths['eeg_clean']} (ref={pp.get('ref')})")

            logs.append({
                "file": base,
                "out_full": out_paths["full"],
                "out_eeg_clean": out_paths["eeg_clean"],
                "annotations_added": ann_info.get("added"),
                "annotations_reason": ann_info.get("reason"),
                "kept_range": info.get("kept_range"),
                "n_blocks_found": info.get("n_found"),
                "status": "OK"
            })
            ok += 1

        except Exception as e:
            log(f"[ERROR] Failed on: {base}")
            log(f"        {repr(e)}")
            logs.append({"file": base, "status": f"FAIL: {repr(e)}"})

    log_path = os.path.join(OUT_DIR, "pipeline_log.csv")
    pd.DataFrame(logs).to_csv(log_path, index=False, encoding="utf-8-sig")

    log("\n================= DONE =================")
    log(f"SUCCESS: {ok} / {len(files)}")
    log(f"[LOG] {log_path}")
    log("========================================\n")


if __name__ == "__main__":
    main()
