from flask import Flask, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import time
import threading
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'health-monitor-secret'
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

CSV_FILE = "/home/sih/Health_MonitoringAI/live_health_data.csv"

latest_data = {
    'heart_rate': None, 'spo2': None,
    'accel_magnitude': 0, 'gyro_magnitude': 0,
    'fall_detected': False, 'fall_confidence': 0,
    'temperature': 36.5, 'timestamp': time.time(),
    'datetime': datetime.now().strftime('%H:%M:%S'),
    'device_status': 'offline',
    'lat': None, 'lon': None, 'gps_fix': False
}

def safe_float(val, default=None):
    try:
        if val is None or str(val).strip() in ('', 'None', 'nan'):
            return default
        return float(val)
    except:
        return default

def update_sensor_data():
    print("📡 Monitoring CSV...")
    last_count = 0
    while True:
        try:
            if os.path.exists(CSV_FILE):
                df = pd.read_csv(CSV_FILE)
                if len(df) > 0:
                    row = df.iloc[-1]
                    accel = safe_float(row.get('accel'), 0.0)
                    global latest_data
                    latest_data = {
                        'heart_rate':      safe_float(row.get('bpm'), None),
                        'spo2':            safe_float(row.get('spo2'), None),
                        'accel_magnitude': round(accel, 4),
                        'gyro_magnitude':  0,
                        'fall_detected':   str(row.get('anomaly', 'Normal')).strip() != 'Normal',
                        'fall_confidence': 0.8 if str(row.get('anomaly', 'Normal')).strip() != 'Normal' else 0.0,
                        'temperature':     36.5,
                        'timestamp':       time.time(),
                        'datetime':        str(row.get('timestamp', datetime.now().strftime('%H:%M:%S'))),
                        'device_status':   'online',
                        'lat':             safe_float(row.get('lat'), None),
                        'lon':             safe_float(row.get('lon'), None),
                        'gps_fix':         str(row.get('gps_fix', 'False')).strip() == 'True',
                    }
                    socketio.emit("sensor_update", latest_data)
                    print(f"📤 online | accel:{accel:.3f} | hr:{latest_data['heart_rate']}")
            else:
                latest_data['device_status'] = 'offline'
                print("⚠️  CSV not found — is main.py running?")
        except Exception as e:
            print("❌ Error:", e)
        time.sleep(1)

@app.route('/')
def index():
    return jsonify({"status": "running"})

@app.route('/api/current')
def current():
    return jsonify(latest_data)

@socketio.on('connect')
def connect():
    print("✅ FRONTEND CONNECTED")
    emit("sensor_update", latest_data)

@socketio.on('disconnect')
def disconnect():
    print("❌ CLIENT DISCONNECTED")

if __name__ == "__main__":
    print("🚀 Backend running at http://localhost:5000")
    threading.Thread(target=update_sensor_data, daemon=True).start()
    socketio.run(app, host="0.0.0.0", port=5000, allow_unsafe_werkzeug=True)
