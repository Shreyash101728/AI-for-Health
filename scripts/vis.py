import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

# helper to find a file with a certain keyword in its name
def find_file(folder, keyword):
    for fname in os.listdir(folder):
        if keyword.lower() in fname.lower():
            # skip event files when looking for plain 'flow' signal
            if keyword.lower() == 'flow':
                if 'event' in fname.lower() or 'profile' in fname.lower():
                    continue
            return os.path.join(folder, fname)
    raise FileNotFoundError(f"Could not find file with '{keyword}' in {folder}")

# reads signal values and start time from a txt file
def load_signal(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    start_time = None
    fs = None
    data_start = None

    for i, line in enumerate(lines):
        if line.startswith('Start Time:'):
            start_time = line.split(':', 1)[1].strip()
        elif line.startswith('Sample Rate:'):
            fs = float(line.split(':', 1)[1].strip())
        elif line.startswith('Data:'):
            data_start = i + 1
            break

    # parse start time
    try:
        start_dt = pd.to_datetime(start_time, format='%m/%d/%Y %I:%M:%S %p')
    except Exception:
        start_dt = pd.to_datetime(start_time, dayfirst=True)

    # read values and build a time index
    df = pd.read_csv(filepath, sep=';', skiprows=data_start, header=None)
    values = df.iloc[:, 1].values
    time_idx = pd.to_timedelta(np.arange(len(values)) / fs, unit='s') + start_dt

    return pd.Series(values, index=time_idx, name='value'), start_dt

# reads the breathing event annotations
def load_events(filepath):
    events = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split(';')
            if len(parts) >= 3 and '-' in parts[0]:
                try:
                    start_str = parts[0].strip().split('-')[0].strip()
                    start_dt = pd.to_datetime(start_str, format='%d.%m.%Y %H:%M:%S,%f')
                    duration = float(parts[1].strip())
                    end_dt = start_dt + pd.Timedelta(seconds=duration)
                    label = parts[2].strip()
                    events.append({'start': start_dt, 'end': end_dt, 'label': label})
                except Exception:
                    continue
    return events

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-name', type=str, required=True, help='Path to participant folder e.g. Data/AP01')
    args = parser.parse_args()

    folder = args.name
    pid = os.path.basename(folder.rstrip('/\\'))

    print(f"Loading data for {pid}...")

    flow_series, _ = load_signal(find_file(folder, 'Flow'))
    thorac_series, _ = load_signal(find_file(folder, 'Thorac'))
    spo2_series, _ = load_signal(find_file(folder, 'SPO2'))
    events = load_events(find_file(folder, 'Flow Events'))

    print("Plotting...")

    # create 3 subplots sharing the same x-axis (time)
    fig, axes = plt.subplots(3, 1, figsize=(20, 12), sharex=True)
    fig.suptitle(f'Sleep Recording — {pid}', fontsize=15)

    # plot each signal
    axes[0].plot(flow_series.index, flow_series.values, color='steelblue', linewidth=0.5, rasterized=True)
    axes[0].set_ylabel('Nasal Airflow')
    axes[0].set_title('Nasal Airflow (32 Hz)')

    axes[1].plot(thorac_series.index, thorac_series.values, color='darkorange', linewidth=0.5, rasterized=True)
    axes[1].set_ylabel('Thoracic Movement')
    axes[1].set_title('Thoracic Movement (32 Hz)')

    axes[2].plot(spo2_series.index, spo2_series.values, color='crimson', linewidth=0.8, rasterized=True)
    axes[2].set_ylabel('SpO2 (%)')
    axes[2].set_title('Oxygen Saturation SpO2 (4 Hz)')

    # overlay breathing events as shaded regions
    colors = {'Hypopnea': 'purple', 'Obstructive Apnea': 'black'}
    for ev in events:
        color = colors.get(ev['label'], 'gray')
        for ax in axes:
            ax.axvspan(ev['start'], ev['end'], alpha=0.25, color=color)

    # legend for event types
    patches = [mpatches.Patch(color=c, alpha=0.4, label=l) for l, c in colors.items()]
    fig.legend(handles=patches, loc='upper right')

    axes[2].set_xlabel('Time')
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.xticks(rotation=45)

    plt.tight_layout()

    os.makedirs('Visualizations', exist_ok=True)
    out_path = os.path.join('Visualizations', f'{pid}_visualization.pdf')
    plt.savefig(out_path, dpi=150)
    print(f"Saved visualization to {out_path}")

if __name__ == '__main__':
    main()
