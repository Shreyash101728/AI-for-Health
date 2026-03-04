import argparse
import os
import pandas as pd
import numpy as np
from scipy import signal
import pickle

# ---- helper functions ----

def find_file(folder, keyword):
    for fname in os.listdir(folder):
        if keyword.lower() in fname.lower():
            if keyword.lower() == 'flow':
                if 'event' in fname.lower() or 'profile' in fname.lower():
                    continue
            return os.path.join(folder, fname)
    raise FileNotFoundError(f"Cannot find file with '{keyword}' in {folder}")

def load_signal(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    start_time_str = None
    fs = None
    data_start = None

    for i, line in enumerate(lines):
        if line.startswith('Start Time:'):
            start_time_str = line.split(':', 1)[1].strip()
        elif line.startswith('Sample Rate:'):
            fs = float(line.split(':', 1)[1].strip())
        elif line.startswith('Data:'):
            data_start = i + 1
            break

    try:
        start_dt = pd.to_datetime(start_time_str, format='%m/%d/%Y %I:%M:%S %p')
    except Exception:
        start_dt = pd.to_datetime(start_time_str, dayfirst=True)

    df = pd.read_csv(filepath, sep=';', skiprows=data_start, header=None)
    values = df.iloc[:, 1].values
    return values, start_dt, fs

def load_events(filepath, ref_start):
    events = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split(';')
            if len(parts) >= 3 and '-' in parts[0]:
                try:
                    start_str = parts[0].strip().split('-')[0].strip()
                    start_dt = pd.to_datetime(start_str, format='%d.%m.%Y %H:%M:%S,%f')
                    dur = float(parts[1].strip().replace(',', '.'))
                    end_dt = start_dt + pd.Timedelta(seconds=dur)
                    label = parts[2].strip()
                    start_sec = (start_dt - ref_start).total_seconds()
                    end_sec = (end_dt - ref_start).total_seconds()
                    events.append({'start_sec': start_sec, 'end_sec': end_sec, 'label': label, 'dur': dur})
                except Exception:
                    continue
    return events

def load_sleep_profile(filepath, ref_start):
    stages = []
    with open(filepath, 'r') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or ';' not in line:
            continue
        if not (line[0].isdigit()):
            continue
        parts = line.split(';')
        if len(parts) >= 2:
            try:
                # try with milliseconds first
                try:
                    dt = pd.to_datetime(parts[0].strip(), format='%d.%m.%Y %H:%M:%S,%f')
                except Exception:
                    dt = pd.to_datetime(parts[0].strip(), format='%d.%m.%Y %H:%M:%S')
                sec = (dt - ref_start).total_seconds()
                stage = parts[1].strip()
                stages.append({'sec': sec, 'stage': stage})
            except Exception:
                continue
    return stages

def get_stage_at(stages, window_mid_sec):
    best = 'Unknown'
    best_diff = float('inf')
    for s in stages:
        diff = abs(s['sec'] - window_mid_sec)
        if diff < best_diff:
            best_diff = diff
            best = s['stage']
    return best

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = fs / 2.0
    b, a = signal.butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return signal.filtfilt(b, a, data)

# ---- main ----

def main():
    parser = argparse.ArgumentParser(description='Create labeled dataset from sleep recordings')
    parser.add_argument('-in_dir', required=True, help='Path to Data folder')
    parser.add_argument('-out_dir', required=True, help='Where to save the CSVs')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    participants = [d for d in os.listdir(args.in_dir) if os.path.isdir(os.path.join(args.in_dir, d))]
    participants.sort()

    breathing_rows = []
    raw_windows_list = [] # to save raw windows for the CNN

    for pid in participants:
        print(f"Processing {pid}...")
        folder = os.path.join(args.in_dir, pid)

        try:
            flow_vals, start_dt, flow_fs = load_signal(find_file(folder, 'Flow'))
            thorac_vals, _, thorac_fs = load_signal(find_file(folder, 'Thorac'))
            spo2_vals, _, spo2_fs = load_signal(find_file(folder, 'SPO2'))
            events = load_events(find_file(folder, 'Flow Events'), start_dt)
        except Exception as e:
            print(f"  Skipping {pid}: {e}")
            continue

        try:
            sleep_file = find_file(folder, 'Sleep')
            stages = load_sleep_profile(sleep_file, start_dt)
        except Exception:
            stages = []

        print(f"  Applying bandpass filter...")
        flow_filt = bandpass_filter(flow_vals, 0.17, 0.4, flow_fs)
        thorac_filt = bandpass_filter(thorac_vals, 0.17, 0.4, thorac_fs)

        total_sec = min(len(flow_filt) / flow_fs, len(thorac_filt) / thorac_fs, len(spo2_vals) / spo2_fs)

        window_sec = 30
        step_sec = 15

        num_windows = int((total_sec - window_sec) / step_sec) + 1

        for i in range(num_windows):
            w_start = i * step_sec
            w_end = w_start + window_sec
            w_mid = (w_start + w_end) / 2.0

            label = 'Normal'
            max_ov = 0
            for ev in events:
                ov = max(0, min(w_end, ev['end_sec']) - max(w_start, ev['start_sec']))
                if ov > 0.5 * ev['dur'] or ov >= 0.5 * window_sec:
                    if ov > max_ov:
                        max_ov = ov
                        label = ev['label']

            stage = get_stage_at(stages, w_mid)

            fi = int(w_start * flow_fs)
            ti = int(w_start * thorac_fs)
            si = int(w_start * spo2_fs)

            fw = flow_filt[fi : fi + int(window_sec * flow_fs)]
            tw = thorac_filt[ti : ti + int(window_sec * thorac_fs)]
            sw = spo2_vals[si : si + int(window_sec * spo2_fs)]

            # repeat spo2 to match 32Hz length (960 samples)
            sw_long = np.repeat(sw, 8) 
            
            # just make sure they are exactly 960
            fw = fw[:960]
            tw = tw[:960]
            sw_long = sw_long[:960]

            # save features for CSV
            row = {
                'participant': pid,
                'start_sec': w_start,
                'flow_mean': np.mean(fw),
                'thorac_mean': np.mean(tw),
                'spo2_mean': np.mean(sw),
                'label': label,
                'stage': stage 
            }
            breathing_rows.append(row)

            # store raw window as a dictionary for the CNN
            raw_windows_list.append({
                'participant': pid,
                'signals': np.stack([fw, tw, sw_long], axis=-1), # shape (960, 3)
                'label': label
            })

    if breathing_rows:
        df = pd.DataFrame(breathing_rows)
        
        # 1. Breathing dataset CSV
        b_path = os.path.join(args.out_dir, 'breathing_dataset.csv')
        df[['participant', 'start_sec', 'flow_mean', 'thorac_mean', 'spo2_mean', 'label']].to_csv(b_path, index=False)
        
        # 2. Sleep stage dataset CSV
        s_path = os.path.join(args.out_dir, 'sleep_stage_dataset.csv')
        df[['participant', 'start_sec', 'flow_mean', 'thorac_mean', 'spo2_mean', 'stage']].to_csv(s_path, index=False)

        # 3. Pickle file for the CNN (raw signals)
        p_path = os.path.join(args.out_dir, 'raw_windows.pkl')
        with open(p_path, 'wb') as f:
            pickle.dump(raw_windows_list, f)

        print(f"\nSaved CSVs and pickle to {args.out_dir}")
        print("\nBreathing labels:\n", df['label'].value_counts())
        print("\nSleep stages:\n", df['stage'].value_counts())
    else:
        print("Done. No data found.")

if __name__ == '__main__':
    main()
