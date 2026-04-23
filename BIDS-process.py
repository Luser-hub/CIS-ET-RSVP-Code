import os
import pandas as pd
import numpy as np
import re
import warnings
import mne
from mne_bids import BIDSPath

warnings.filterwarnings('ignore')

# Configuration parameters
TARGET_SUBJECT = "01"
TARGET_TASK = "SingleTarget"

# Path configuration (generic, portable paths)
BIDS_ROOT = './bids_data'
BIDS_TEST = './test'
CODE23_INPUT_ROOT = os.path.join(BIDS_TEST, "code23_input")
CODE23_OUTPUT_ROOT = os.path.join(BIDS_TEST, "code23_output")

# Task configuration
TASK_CONFIG = {
    "SingleTarget": {"trial_num": 10, "has_marker2": False},
    "MultiTarget": {"trial_num": 20, "has_marker2": True}
}
SAMPLING_RATE = 1000

# Ensure directories exist
os.makedirs(CODE23_INPUT_ROOT, exist_ok=True)
os.makedirs(CODE23_OUTPUT_ROOT, exist_ok=True)

# Print initial configuration
print(f"\n{'=' * 80}")
print(f"Initial Configuration")
print(f"{'=' * 80}")
print(f"Target Subject: {TARGET_SUBJECT}")
print(f"Target Task: {TARGET_TASK}")
print(f"BIDS Root Directory: {BIDS_ROOT}")
print(f"Converted Input Directory: {CODE23_INPUT_ROOT}")
print(f"Final Output Directory: {CODE23_OUTPUT_ROOT}")
print(f"{'=' * 80}")


# ============================ Core Bridge: BIDS to CSV Conversion ============================
def bids_to_csv(subject_id, task):
    """
    Convert BIDS format (BrainVision) to raw CSV format for downstream processing
    :param subject_id: Subject ID (e.g., '01')
    :param task: Task name (SingleTarget/MultiTarget)
    :return: Root directory of converted EEG/event files
    """
    print(f"\n{'=' * 60}")
    print(f"BIDS to CSV - Subject {subject_id} | Task {task}")
    print(f"{'=' * 60}")

    subject = f"sub-{subject_id}"
    task_trial_num = TASK_CONFIG[task]["trial_num"]

    target_dir = os.path.join(CODE23_INPUT_ROOT, subject, task)
    os.makedirs(target_dir, exist_ok=True)
    print(f"Converted CSV root directory: {target_dir}")

    for trial_id in range(1, task_trial_num + 1):
        print(f"\nProcessing Trial {trial_id}")

        session = "ses-01" if trial_id <= task_trial_num // 2 else "ses-02"
        print(f"  Matched Session: {session}")

        bids_path = BIDSPath(
            root=BIDS_ROOT,
            subject=subject_id,
            session=session.split("-")[1],
            task=task,
            run=f"{trial_id:02d}",
            datatype="eeg",
            suffix="eeg"
        )
        print(f"  BIDS file path: {bids_path.fpath}")

        try:
            raw = mne.io.read_raw_brainvision(bids_path.fpath, preload=True, verbose=False)
            print(f"  Successfully read BIDS file: {bids_path.fpath}")

            eeg_data = raw.get_data().T
            ch_names = [f"|CH{i + 1}-0" for i in range(len(raw.ch_names))]
            eeg_df = pd.DataFrame(eeg_data, columns=ch_names)

            eeg_filename = f"Entity_trial{trial_id}_TiTan(COM10).csv"
            eeg_save_path = os.path.join(target_dir, eeg_filename)
            eeg_df.to_csv(eeg_save_path, index=False, encoding='utf-8-sig')
            print(f"  EEG data saved to: {eeg_save_path}")

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            print(f"  Extracted events: {len(events)} | Event types: {event_id}")

            event_data = []
            for event in events:
                sample_idx = event[0]
                marker = event[2]

                total_seconds = sample_idx / SAMPLING_RATE
                hours = int(total_seconds // 3600)
                minutes = int((total_seconds % 3600) // 60)
                seconds = total_seconds % 60
                time_str = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}".replace(".", ":").replace("::", ".")

                if marker == 0:
                    event_name = "0 (1)"
                elif marker == 1:
                    event_name = "1"
                elif marker == 2:
                    event_name = "2"
                else:
                    continue

                event_data.append({"编码时间": time_str, "事件名称": event_name})

            event_filename = f"trial{trial_id}_事件编码.csv"
            event_save_path = os.path.join(target_dir, event_filename)
            pd.DataFrame(event_data).to_csv(event_save_path, index=False, encoding='utf-8-sig')
            print(f"  Event data saved to: {event_save_path}")
            print(f"Trial {trial_id} conversion complete")

        except Exception as e:
            print(f"Trial {trial_id} conversion failed: {str(e)}")
            print(f"  Failed path: {bids_path.fpath if 'bids_path' in locals() else 'Unknown'}")
            continue

    print(f"\nSubject {subject_id} ({task}) BIDS to CSV conversion finished")
    print(f"Converted files saved to: {target_dir}")
    return target_dir


# ============================ Core Processing Logic ============================
def parse_event_time(event_time_str):
    """Parse time string into total seconds"""
    try:
        time_parts = re.split(r'[:.]', event_time_str.strip())
        if len(time_parts) >= 3:
            hours = int(time_parts[0]) if time_parts[0] else 0
            minutes = int(time_parts[1]) if time_parts[1] else 0
            seconds = float(f"{time_parts[2]}.{time_parts[3]}") if len(time_parts) >= 4 else int(time_parts[2])
            total_seconds = hours * 3600 + minutes * 60 + seconds
            return total_seconds
        else:
            minutes, seconds_with_ms = event_time_str.split(':', 1)
            total_seconds = int(minutes) * 60 + float(seconds_with_ms)
            return total_seconds
    except Exception as e:
        print(f"Time parsing failed: {event_time_str} | Error: {e}")
        return np.nan


def align_eeg_event_time(eeg_df, event_df):
    """Align EEG and event timestamps"""
    print("\nRaw Event Data (First 5 Rows)")
    print(event_df[['编码时间', '事件名称']].head())

    eeg_df['eeg_relative_time'] = np.arange(len(eeg_df)) / SAMPLING_RATE
    event_df['event_relative_time'] = event_df['编码时间'].apply(parse_event_time)
    eeg_df['aligned_time'] = eeg_df['eeg_relative_time']

    valid_times = event_df['event_relative_time'].dropna()
    if len(valid_times) > 0:
        print(f"\nTime Parsing Example")
        print(f"  Original: {event_df['编码时间'].iloc[0]} -> Parsed: {event_df['event_relative_time'].iloc[0]:.3f}s")
        print(f"  Valid time points: {len(valid_times)}")
    else:
        print(f"\nNo valid time data")

    return eeg_df, event_df


def add_event_marker_column(eeg_df, event_df, has_marker2):
    """Add event marker column to EEG data"""
    eeg_df['event_marker'] = ""

    print("\nUnique Event Names")
    unique_event_names = event_df['事件名称'].dropna().unique()
    for idx, name in enumerate(unique_event_names):
        clean_name = name.strip()
        print(f"  [{idx}] Original: '{name}' | Stripped: '{clean_name}'")

    if has_marker2:
        maker_pattern = r'^0 \(\d+\)$|^\s*1\s*$|^\s*2\s*$'
    else:
        maker_pattern = r'^0 \(\d+\)$|^\s*1\s*$'

    print(f"\nUsing pattern: {maker_pattern}")

    maker_events = event_df[
        event_df['事件名称'].str.match(maker_pattern, na=False) &
        event_df['event_relative_time'].notna()
    ].copy()

    print(f"\nMarker Event Filtering")
    print(f"  Total events: {len(event_df)}")
    print(f"  Matching events: {len(maker_events)}")
    if len(maker_events) > 0:
        print(maker_events[['编码时间', '事件名称', 'event_relative_time']].head(10))

    match_count_0 = 0
    match_count_1 = 0
    match_count_2 = 0

    for _, event_row in maker_events.iterrows():
        event_time = event_row['event_relative_time']
        event_name = event_row['事件名称'].strip()

        time_diff = np.abs(eeg_df['aligned_time'] - event_time)
        closest_idx = time_diff.idxmin()
        min_diff = time_diff[closest_idx]

        if min_diff < 2 / SAMPLING_RATE:
            if event_name.startswith('0'):
                eeg_df.loc[closest_idx, 'event_marker'] = 0
                match_count_0 += 1
            elif event_name == '1':
                eeg_df.loc[closest_idx, 'event_marker'] = 1
                match_count_1 += 1
            elif event_name == '2' and has_marker2:
                eeg_df.loc[closest_idx, 'event_marker'] = 2
                match_count_2 += 1
        else:
            print(f"Event {event_name} no matching EEG sample (min diff: {min_diff:.3f}s)")

    print(f"\nMarker Matching Results")
    print(f"  Marker 0: {match_count_0}")
    print(f"  Marker 1: {match_count_1}")
    if has_marker2:
        print(f"  Marker 2: {match_count_2}")
    total_count = match_count_0 + match_count_1 + (match_count_2 if has_marker2 else 0)
    print(f"  Total markers: {total_count}")

    return eeg_df


def process_single_trial(trial_id, input_dir, output_dir, has_marker2):
    """Process one trial"""
    print(f"\n" + "=" * 50)
    print(f"Processing Trial {trial_id}")
    print("=" * 50)

    eeg_file = os.path.join(input_dir, f"Entity_trial{trial_id}_TiTan(COM10).csv")
    event_file = os.path.join(input_dir, f"trial{trial_id}_事件编码.csv")
    print(f"Input files:")
    print(f"  EEG: {eeg_file}")
    print(f"  Event: {event_file}")

    if not os.path.exists(eeg_file):
        print(f"EEG file not found: {eeg_file}")
        return None
    if not os.path.exists(event_file):
        print(f"Event file not found: {event_file}")
        return None

    try:
        eeg_df = pd.read_csv(eeg_file, encoding='utf-8')
    except:
        eeg_df = pd.read_csv(eeg_file, encoding='gbk')

    try:
        event_df = pd.read_csv(event_file, encoding='utf-8')
    except:
        event_df = pd.read_csv(event_file, encoding='gbk')

    print(f"Data loaded - EEG: {len(eeg_df)} rows | Events: {len(event_df)} rows")

    eeg_df, event_df = align_eeg_event_time(eeg_df, event_df)
    eeg_df = add_event_marker_column(eeg_df, event_df, has_marker2)

    event_df['matched_eeg_index'] = ""
    maker_pattern = r'^0 \(\d+\)$|^1$' + (r'|^2$' if has_marker2 else '')
    maker_events = event_df[event_df['事件名称'].str.match(maker_pattern, na=False)]
    maker_events = maker_events.dropna(subset=['event_relative_time'])

    for idx, event_row in maker_events.iterrows():
        event_time = event_row['event_relative_time']
        time_diff = np.abs(eeg_df['aligned_time'] - event_time)
        closest_idx = time_diff.idxmin()
        event_df.loc[idx, 'matched_eeg_index'] = closest_idx

    eeg_output_path = os.path.join(output_dir, f"trial_{trial_id}_eeg_with_marker.csv")
    event_output_path = os.path.join(output_dir, f"trial_{trial_id}_event_aligned.csv")
    print(f"\nOutput files:")
    print(f"  EEG with markers: {eeg_output_path}")
    print(f"  Aligned events: {event_output_path}")

    eeg_df.to_csv(eeg_output_path, index=False, encoding='utf-8-sig')
    event_df.to_csv(event_output_path, index=False, encoding='utf-8-sig')
    print(f"Output files saved")

    result = {
        'trial_id': trial_id,
        'eeg_samples': len(eeg_df),
        'maker_count': len(maker_events),
        'marker_0_count': sum(eeg_df['event_marker'] == 0),
        'marker_1_count': sum(eeg_df['event_marker'] == 1)
    }
    if has_marker2:
        result['marker_2_count'] = sum(eeg_df['event_marker'] == 2)

    return result


def process_single_subject_single_task(subject_id, task):
    """Process one subject and one task"""
    if task not in TASK_CONFIG:
        print(f"Unknown task: {task}. Use SingleTarget or MultiTarget")
        return

    input_dir = bids_to_csv(subject_id, task)
    output_dir = os.path.join(CODE23_OUTPUT_ROOT, f"sub-{subject_id}", task)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Processing - Subject {subject_id} | Task {task}")
    print(f"{'=' * 60}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")

    task_config = TASK_CONFIG[task]
    process_summary = []

    for trial_id in range(1, task_config["trial_num"] + 1):
        result = process_single_trial(trial_id, input_dir, output_dir, task_config["has_marker2"])
        if result:
            process_summary.append(result)

    summary_path = os.path.join(output_dir, "processing_summary.csv")
    summary_df = pd.DataFrame(process_summary)
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"\nSummary saved to: {summary_path}")

    print("\n" + "=" * 60)
    print("Batch Processing Summary")
    print("=" * 60)
    if not summary_df.empty:
        print(summary_df.to_string(index=False))
        total_markers = summary_df['marker_0_count'].sum() + summary_df['marker_1_count'].sum()
        if task_config["has_marker2"]:
            total_markers += summary_df['marker_2_count'].sum()

        print(f"\nStatistics:")
        print(f"  Total trials: {len(summary_df)}")
        print(f"  Marker 0: {summary_df['marker_0_count'].sum()}")
        print(f"  Marker 1: {summary_df['marker_1_count'].sum()}")
        if task_config["has_marker2"]:
            print(f"  Marker 2: {summary_df['marker_2_count'].sum()}")
        print(f"  Total markers: {total_markers}")
        print(f"  Average markers per trial: {total_markers / len(summary_df):.1f}")
    else:
        print("No valid results")

    print(f"\n{'=' * 60}")
    print(f"All processing completed")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Summary report: {summary_path}")
    print(f"{'=' * 60}")


# ============================ Main ============================
if __name__ == "__main__":
    process_single_subject_single_task(TARGET_SUBJECT, TARGET_TASK)