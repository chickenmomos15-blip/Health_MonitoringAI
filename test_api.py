from flask import Flask, jsonify
from flask_socketio import SocketIO
import csv
import time

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

CSV_FILE = "live_health_data.csv"

@app.route("/")
def home():
    return jsonify({"status": "running"})

@app.route("/api/status")
def status():
    return jsonify({"status": "OK"})

def stream_csv():
    last_line = 0

    while True:
        try:
            with open(CSV_FILE, "r") as f:
                data = list(csv.DictReader(f))

                if len(data) > last_line:
                    new_rows = data[last_line:]
                    last_line = len(data)

                    for row in new_rows:
                        socketio.emit("sensor_data", row)

        except Exception as e:
            print("Error:", e)

        time.sleep(1)

@socketio.on("connect")
def connect():
    print("Client connected")

if __name__ == "__main__":
    socketio.start_background_task(stream_csv)
    socketio.run(app, host="0.0.0.0", port=5000)