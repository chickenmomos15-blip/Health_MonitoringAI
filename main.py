import time
import math
import csv
import os
import threading
import serial
from datetime import datetime

# -------------------- CONFIG -------------------- #
CSV_FILE      = "/home/sih/Health_MonitoringAI/live_health_data.csv"
ARDUINO_PORT  = "/dev/ttyACM0"
ARDUINO_BAUD  = 9600

# -------------------- CSV SETUP -------------------- #

def init_csv():
    print("📁 Initializing CSV...")
    os.makedirs(os.path.dirname(CSV_FILE), exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "bpm", "temperature",
                "ax", "ay", "az", "accel",
                "lat", "lon", "gps_fix",
                "health_score", "anomaly"
            ])
        print("📄 New CSV created")
    else:
        print("📄 CSV exists, appending...")

def save_to_csv(data):
    try:
        with open(CSV_FILE, "a", newline="") as f:
            csv.writer(f).writerow(data)
    except Exception as e:
        print("❌ CSV write error:", e)

# -------------------- HEALTH FEATURES -------------------- #

def calculate_health_score(bpm, temp, accel):
    score = 100
    if bpm < 50 or bpm > 120:
        score -= 20
    if temp is not None:
        if temp < 36.0 or temp > 37.5:
            score -= 20
    if accel > 2.5:
        score -= 15
    return max(score, 0)

def detect_anomaly(bpm, temp, accel):
    if bpm > 130 and accel < 0.5:
        return "High Heart Rate"
    if bpm > 0 and bpm < 40:
        return "Low Heart Rate"
    if accel > 3.0:
        return "Sudden Movement"
    if temp is not None and temp > 38.0:
        return "Fever Detected"
    return "Normal"

# -------------------- ARDUINO SERIAL READER -------------------- #

class ArduinoReader:
    """
    Reads lines from Arduino over Serial in a background thread.
    Expected format:
      HR:75,TEMP:36.90,AX:0.12,AY:0.03,AZ:1.01,LAT:12.9716,LON:77.5946
    """

    def __init__(self):
        self.available = False
        self.bpm  = 0
        self.temp = None
        self.ax   = 0.0
        self.ay   = 0.0
        self.az   = 0.0
        self.lat  = None
        self.lon  = None
        self.gps_fix = False
        self._lock = threading.Lock()
        self._setup()

    def _setup(self):
        try:
            self._serial = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=2)
            time.sleep(2)  # wait for Arduino to reset
            t = threading.Thread(target=self._read_loop, daemon=True)
            t.start()
            self.available = True
            print(f"✅ Arduino connected on {ARDUINO_PORT} at {ARDUINO_BAUD} baud")
        except Exception as e:
            print(f"❌ Arduino connection error: {e}")

    def _parse_line(self, line):
        """Parse: HR:75,TEMP:36.90,AX:0.12,AY:0.03,AZ:1.01,LAT:12.97,LON:77.59"""
        try:
            data = {}
            for part in line.split(","):
                part = part.strip()
                if ":" in part:
                    key, val = part.split(":", 1)
                    data[key.strip()] = val.strip()

            with self._lock:
                if "HR"   in data: self.bpm  = float(data["HR"])
                if "TEMP" in data: self.temp = float(data["TEMP"])
                if "AX"   in data: self.ax   = float(data["AX"])
                if "AY"   in data: self.ay   = float(data["AY"])
                if "AZ"   in data: self.az   = float(data["AZ"])
                if "LAT"  in data:
                    lat = float(data["LAT"])
                    lon = float(data.get("LON", 0))
                    if lat != 0.0 and lon != 0.0:
                        self.lat     = lat
                        self.lon     = lon
                        self.gps_fix = True
                    else:
                        self.gps_fix = False
        except Exception:
            pass

    def _read_loop(self):
        while True:
            try:
                line = self._serial.readline().decode("utf-8", errors="replace").strip()
                if line and not line.startswith("READY") and not line.endswith("initialized"):
                    self._parse_line(line)
            except Exception:
                time.sleep(0.5)

    def read(self):
        with self._lock:
            return {
                "bpm":     self.bpm,
                "temp":    self.temp,
                "ax":      self.ax,
                "ay":      self.ay,
                "az":      self.az,
                "lat":     self.lat,
                "lon":     self.lon,
                "gps_fix": self.gps_fix
            }

# -------------------- MAIN SYSTEM -------------------- #

class HealthMonitor:
    def __init__(self):
        print("\n🚀 Initializing Health Monitor...\n")
        init_csv()
        self.arduino = ArduinoReader()
        self.sample_count = 0

        if self.arduino.available:
            print("⏳ Warming up sensors (3s)...")
            time.sleep(3)

        print("\n✅ System ready\n")

    def run(self):
        print("📊 System Running — Press CTRL+C to stop\n")

        try:
            while True:
                dt   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                data = self.arduino.read()

                bpm  = data["bpm"]
                temp = data["temp"]
                ax   = data["ax"]
                ay   = data["ay"]
                az   = data["az"]
                accel = round(math.sqrt(ax**2 + ay**2 + az**2), 4)

                health_score = calculate_health_score(bpm, temp, accel)
                anomaly      = detect_anomaly(bpm, temp, accel)

                # Adaptive sampling
                delay = 0.05 if accel > 2 else 1.0

                save_to_csv([
                    dt, bpm, temp,
                    ax, ay, az, accel,
                    data["lat"], data["lon"], data["gps_fix"],
                    health_score, anomaly
                ])

                temp_str = f"{temp:.2f}°C" if temp is not None else "N/A"
                gps_str  = (
                    f"📍 {data['lat']:.4f}, {data['lon']:.4f}"
                    if data["gps_fix"] else "📍 Waiting for GPS fix..."
                )

                print(f"[{self.sample_count:04d}] {dt}")
                print(f"❤️  HR: {bpm} bpm  |  🌡️  Temp: {temp_str}")
                print(f"📈 Accel: {accel:.3f} g  (ax={ax:.2f} ay={ay:.2f} az={az:.2f})")
                print(f"🧠 Score: {health_score}  |  ⚠️  {anomaly}")
                print(gps_str)
                print("-" * 50)

                self.sample_count += 1
                time.sleep(delay)

        except KeyboardInterrupt:
            print("\n🛑 System stopped cleanly")

# -------------------- RUN -------------------- #

if __name__ == "__main__":
    monitor = HealthMonitor()
    monitor.run()
