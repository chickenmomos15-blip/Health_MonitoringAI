from flask import Flask, jsonify
from flask_socketio import SocketIO
import csv
import time

app = Flask(__name__)

# ✅ FIXED (NO eventlet)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

CSV_FILE = "/home/sih/Health_MonitoringAI/live_health_data.csv"

@app.route("/")
def home():
    return jsonify({"status": "running"})

def stream_csv():
    print("📡 Streaming CSV...")
    last_line = 0

    while True:
        try:
            with open(CSV_FILE, "r") as f:
                data = list(csv.DictReader(f))

                if len(data) > last_line:
                    new_rows = data[last_line:]
                    last_line = len(data)

                    for row in new_rows:
                        formatted = {
                            "heart_rate": float(row.get("bpm", 0) or 0),
                            "spo2": float(row.get("spo2", 0) or 0),
                            "accel_magnitude": float(row.get("accel", 0) or 0),
                            "gyro_magnitude": 0,
                            "fall_detected": row.get("anomaly", "Normal") != "Normal",
                            "fall_confidence": 0.8 if row.get("anomaly", "Normal") != "Normal" else 0.0,
                            "temperature": 36.5,
                            "datetime": row.get("timestamp", "--:--:--"),
                            "device_status": "online"
                        }

                        socketio.emit("sensor_update", formatted)
                        print("📤 Sent:", formatted)

        except Exception as e:
            print("❌ Error:", e)

        time.sleep(1)

@socketio.on("connect")
def connect():
    print("✅ Client connected")

if __name__ == "__main__":
    print("🚀 Server starting...")

    socketio.start_background_task(stream_csv)

    socketio.run(
        app,
        host="0.0.0.0",
        port=5000,
        allow_unsafe_werkzeug=True
    )