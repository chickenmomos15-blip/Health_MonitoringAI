# fall_detector.py - Updated for MobiAct Dataset v2.0
#
# MobiAct Dataset structure:
#   Columns : rel_time, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, azimuth, pitch, roll, label
#   Fall types (label = 1) : FOL, FKL, BSC, SDL
#   ADL types  (label = 0) : CHU, SCH, STU, STN, CSI, CSO, JOG, JUM, SIT, STD, WAL
#   File naming: <TYPE>_<subject_id>_<trial>_annotated.csv
#
# Download dataset: https://bmi.hmu.gr/the-mobiact-dataset-v2/

import os
import glob
import joblib
import numpy as np
import pandas as pd
from collections import deque
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import time
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# ── MobiAct column mapping to internal names ──────────────────────────────────
# MobiAct uses acc_x/acc_y/acc_z and gyro_x/gyro_y/gyro_z
COLUMN_MAP = {
    'acc_x':  'ax',
    'acc_y':  'ay',
    'acc_z':  'az',
    'gyro_x': 'gx',
    'gyro_y': 'gy',
    'gyro_z': 'gz',
}

# Activity codes and their binary fall label
FALL_TYPES = {'FOL', 'FKL', 'BSC', 'SDL'}   # label → 1
ADL_TYPES  = {'CHU', 'SCH', 'STU', 'STN',   # label → 0
              'CSI', 'CSO', 'JOG', 'JUM',
              'SIT', 'STD', 'WAL'}

REQUIRED_COLS = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']


# ── Dataset loader ─────────────────────────────────────────────────────────────

def load_mobiact_dataset(dataset_root: str) -> pd.DataFrame:
    """
    Recursively load all *_annotated.csv files from the MobiAct v2 folder.

    Parameters
    ----------
    dataset_root : str
        Path to the top-level MobiAct_Dataset_v2.0 folder that contains
        an 'Annotated Data' sub-directory with one folder per activity type.

    Returns
    -------
    pd.DataFrame with columns: ax, ay, az, gx, gy, gz, is_fall
    """
    annotated_root = os.path.join(dataset_root, 'Annotated Data')
    if not os.path.isdir(annotated_root):
        # Fallback: search the whole tree
        annotated_root = dataset_root

    pattern = os.path.join(annotated_root, '**', '*_annotated.csv')
    csv_files = glob.glob(pattern, recursive=True)

    if not csv_files:
        raise FileNotFoundError(
            f"No '*_annotated.csv' files found under: {annotated_root}\n"
            "Make sure 'dataset_root' points to the MobiAct_Dataset_v2.0 folder."
        )

    frames = []
    for filepath in csv_files:
        # Derive activity type from filename: FOL_1_1_annotated.csv → FOL
        basename = os.path.basename(filepath)
        activity_code = basename.split('_')[0].upper()

        if activity_code not in FALL_TYPES and activity_code not in ADL_TYPES:
            continue  # skip unknown activity codes

        try:
            df = pd.read_csv(filepath, usecols=REQUIRED_COLS)
        except ValueError:
            # Some files may be missing columns — skip gracefully
            continue

        df = df.rename(columns=COLUMN_MAP)
        df['is_fall'] = 1 if activity_code in FALL_TYPES else 0
        frames.append(df)

    if not frames:
        raise RuntimeError("Dataset loaded 0 rows. Check that CSV files contain the expected columns.")

    full_df = pd.concat(frames, ignore_index=True)
    full_df.dropna(inplace=True)
    print(f"✅ Loaded {len(full_df):,} rows  |  "
          f"Falls: {full_df['is_fall'].sum():,}  |  "
          f"Non-falls: {(full_df['is_fall'] == 0).sum():,}")
    return full_df


# ── Feature extraction (unchanged logic, now reads correct column names) ───────

def extract_features_from_row(row: pd.Series,
                               prev_row: pd.Series | None) -> dict:
    """
    Extract the five features expected by the Random Forest model from a
    single sensor reading.  Column names must already be mapped to
    ax/ay/az/gx/gy/gz before calling this function.
    """
    accel_magnitude = np.sqrt(row['ax']**2 + row['ay']**2 + row['az']**2)
    gyro_magnitude  = np.sqrt(row['gx']**2 + row['gy']**2 + row['gz']**2)
    vertical_deviation = abs(row['az'] - 1.0)

    if prev_row is not None:
        prev_accel_mag = np.sqrt(prev_row['ax']**2 + prev_row['ay']**2 + prev_row['az']**2)
        prev_gyro_mag  = np.sqrt(prev_row['gx']**2 + prev_row['gy']**2 + prev_row['gz']**2)
        accel_change = accel_magnitude - prev_accel_mag
        gyro_change  = gyro_magnitude  - prev_gyro_mag
    else:
        accel_change = 0.0
        gyro_change  = 0.0

    return {
        'accel_magnitude':   accel_magnitude,
        'gyro_magnitude':    gyro_magnitude,
        'accel_change':      accel_change,
        'gyro_change':       gyro_change,
        'vertical_deviation': vertical_deviation,
    }


def build_feature_matrix(df: pd.DataFrame):
    """
    Convert a raw sensor DataFrame (with ax/ay/az/gx/gy/gz/is_fall columns)
    into a feature matrix X and label vector y, suitable for sklearn.
    """
    feature_rows = []
    labels = []

    prev_row = None
    for _, row in df.iterrows():
        feat = extract_features_from_row(row, prev_row)
        feature_rows.append(feat)
        labels.append(row['is_fall'])
        prev_row = row

    X = pd.DataFrame(feature_rows)
    y = np.array(labels)
    return X, y


# ── Model training ─────────────────────────────────────────────────────────────

def train_fall_detector(dataset_root: str, model_save_path: str = 'fall_detector_model.pkl'):
    """
    Load the MobiAct dataset, extract features, train a Random Forest
    classifier, print evaluation metrics, and save the model.

    Parameters
    ----------
    dataset_root   : Path to MobiAct_Dataset_v2.0 folder.
    model_save_path: Where to save the trained model (.pkl).
    """
    print("📂 Loading MobiAct dataset …")
    df = load_mobiact_dataset(dataset_root)

    print("⚙️  Extracting features …")
    X, y = build_feature_matrix(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🌲 Training Random Forest …")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n📊 Evaluation on test set:")
    print(classification_report(y_test, y_pred, target_names=['Non-fall', 'Fall']))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, model_save_path)
    print(f"\n💾 Model saved to: {model_save_path}")
    return model


# ── Real-time fall detector (unchanged API, updated internals) ─────────────────

class RealTimeFallDetector:
    def __init__(self, model_path: str):
        """Load the trained Random Forest model."""
        try:
            self.model = joblib.load(model_path)
            self.data_buffer = deque(maxlen=10)
            self.last_prediction_time = 0
            self.fall_detected = False
            self.fall_count = 0
            print("✅ Fall detection model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading fall detection model: {e}")
            self.model = None

    def extract_features(self, sensor_data: dict) -> dict:
        """
        Extract features from a live sensor reading.

        sensor_data must contain keys: ax, ay, az, gx, gy, gz
        (matching the MobiAct column mapping defined above).
        """
        row = pd.Series(sensor_data)
        prev_row = pd.Series(self.data_buffer[-1]) if self.data_buffer else None
        return extract_features_from_row(row, prev_row)

    def predict_fall(self, sensor_data: dict) -> dict:
        """Predict fall with proper feature DataFrame (mirrors training pipeline)."""
        if self.model is None:
            return {'fall_detected': False, 'confidence': 0.0, 'features': {}}

        features = self.extract_features(sensor_data)
        self.data_buffer.append(sensor_data)

        feature_df = pd.DataFrame([features])

        try:
            prediction  = self.model.predict(feature_df)[0]
            probability = self.model.predict_proba(feature_df)[0]
            confidence  = max(probability)
        except Exception:
            # Fallback to numpy array
            feature_array = np.array([[
                features['accel_magnitude'],
                features['gyro_magnitude'],
                features['accel_change'],
                features['gyro_change'],
                features['vertical_deviation'],
            ]])
            prediction  = self.model.predict(feature_array)[0]
            probability = self.model.predict_proba(feature_array)[0]
            confidence  = max(probability)

        return {
            'fall_detected': bool(prediction),
            'confidence':    confidence,
            'features':      features,
            'timestamp':     time.time(),
        }

    def process_sensor_reading(self, sensor_data: dict) -> dict:
        """
        Process one sensor reading dict with keys ax, ay, az, gx, gy, gz.
        Alerts only on high-confidence falls (>0.8) with a 3-second cooldown.
        """
        result = self.predict_fall(sensor_data)

        if result['fall_detected'] and result['confidence'] > 0.8:
            if not self.fall_detected:
                self.fall_detected = True
                self.fall_count += 1
                self._send_fall_alert(result)
                self.last_prediction_time = time.time()

        if self.fall_detected and (time.time() - self.last_prediction_time) > 3:
            self.fall_detected = False

        return result

    def _send_fall_alert(self, result: dict):
        """Print a fall alert to the console."""
        print("\n" + "🚨" * 15)
        print(f"   FALL DETECTED #{self.fall_count}!")
        print(f"   Confidence : {result['confidence']:.2f}")
        print(f"   Accel mag  : {result['features']['accel_magnitude']:.3f} g")
        print(f"   Gyro mag   : {result['features']['gyro_magnitude']:.1f} °/s")
        print(f"   Time       : {time.strftime('%H:%M:%S')}")
        print("🚨" * 15 + "\n")


# ── Replay helper: run the detector on a MobiAct CSV file ─────────────────────

def replay_mobiact_file(csv_path: str, detector: RealTimeFallDetector):
    """
    Replay a single MobiAct annotated CSV through the real-time detector.
    Useful for offline testing / validation.

    Parameters
    ----------
    csv_path : Path to a single *_annotated.csv file.
    detector : An initialised RealTimeFallDetector instance.
    """
    df = pd.read_csv(csv_path, usecols=REQUIRED_COLS + ['label'] if 'label' in
                     pd.read_csv(csv_path, nrows=0).columns else REQUIRED_COLS)
    df = df.rename(columns=COLUMN_MAP)

    print(f"\n▶ Replaying: {os.path.basename(csv_path)}  ({len(df)} rows)")
    correct, total = 0, 0

    for idx, row in df.iterrows():
        sensor_data = {k: row[k] for k in ['ax', 'ay', 'az', 'gx', 'gy', 'gz']}
        result = detector.process_sensor_reading(sensor_data)

        if 'label' in df.columns:
            ground_truth = int(row['label'])
            predicted    = int(result['fall_detected'])
            correct += int(predicted == ground_truth)
            total   += 1

    if total:
        print(f"   Accuracy on this file: {correct / total:.1%}  ({correct}/{total})")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='MobiAct Fall Detector')
    sub = parser.add_subparsers(dest='cmd')

    # Train sub-command
    t = sub.add_parser('train', help='Train and save the model from MobiAct data')
    t.add_argument('dataset_root', help='Path to MobiAct_Dataset_v2.0 folder')
    t.add_argument('--model', default='fall_detector_model.pkl', help='Output model path')

    # Replay sub-command
    r = sub.add_parser('replay', help='Replay a single annotated CSV file')
    r.add_argument('csv_file',   help='Path to a *_annotated.csv file')
    r.add_argument('--model',    default='fall_detector_model.pkl', help='Trained model path')

    args = parser.parse_args()

    if args.cmd == 'train':
        train_fall_detector(args.dataset_root, args.model)

    elif args.cmd == 'replay':
        detector = RealTimeFallDetector(args.model)
        replay_mobiact_file(args.csv_file, detector)

    else:
        parser.print_help()
