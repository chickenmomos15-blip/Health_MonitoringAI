// ============================================================
//  Health Monitor — Arduino Uno
//  Sensors: MAX30102 (HR), MPU9250 (Accel), GPS (SoftwareSerial)
//  Output:  HR:xx,TEMP:xx.x,AX:x.xx,AY:x.xx,AZ:x.xx,LAT:xx.xxxx,LON:xx.xxxx
// ============================================================

#include <Wire.h>
#include <SoftwareSerial.h>

// -------------------- GPS -------------------- //
// GPS TX → Arduino Pin 4 (our RX)
// GPS RX → Arduino Pin 3 (our TX)
SoftwareSerial gpsSerial(2, 3);  // GPS TX → Pin 2 (RX), GPS RX → Pin 3 (TX)

float gpsLat = 0.0;
float gpsLon = 0.0;
bool  gpsFix = false;
String gpsBuffer = "";

// -------------------- MPU9250 -------------------- //
#define MPU_ADDR     0x68
#define PWR_MGMT_1   0x6B
#define ACCEL_XOUT_H 0x3B

float ax = 0.0, ay = 0.0, az = 0.0;

void initMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(PWR_MGMT_1);
  Wire.write(0x00); // wake up
  Wire.endTransmission(true);
  delay(100);
  Serial.println("MPU9250 initialized");
}

void readMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 6, true);

  int16_t rawX = (Wire.read() << 8) | Wire.read();
  int16_t rawY = (Wire.read() << 8) | Wire.read();
  int16_t rawZ = (Wire.read() << 8) | Wire.read();

  ax = rawX / 16384.0;
  ay = rawY / 16384.0;
  az = rawZ / 16384.0;
}

// -------------------- MAX30102 -------------------- //
#define MAX30102_ADDR        0x57
#define REG_INTR_ENABLE_1    0x02
#define REG_INTR_ENABLE_2    0x03
#define REG_FIFO_WR_PTR      0x04
#define REG_OVF_COUNTER      0x05
#define REG_FIFO_RD_PTR      0x06
#define REG_FIFO_DATA        0x07
#define REG_FIFO_CONFIG      0x08
#define REG_MODE_CONFIG      0x09
#define REG_SPO2_CONFIG      0x0A
#define REG_LED1_PA          0x0C
#define REG_LED2_PA          0x0D
#define REG_TEMP_INTR        0x1F
#define REG_TEMP_FRAC        0x20
#define REG_TEMP_CONFIG      0x21
#define REG_REV_ID           0xFE
#define REG_PART_ID          0xFF

uint32_t irBuffer[100], redBuffer[100];
int32_t  heartRate;
bool     validHR;
float    temperature = 0.0;

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MAX30102_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(MAX30102_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(MAX30102_ADDR, 1, true);
  return Wire.read();
}

void initMAX30102() {
  writeReg(REG_MODE_CONFIG,    0x40); // reset
  delay(100);
  writeReg(REG_INTR_ENABLE_1,  0xC0);
  writeReg(REG_INTR_ENABLE_2,  0x00);
  writeReg(REG_FIFO_WR_PTR,    0x00);
  writeReg(REG_OVF_COUNTER,    0x00);
  writeReg(REG_FIFO_RD_PTR,    0x00);
  writeReg(REG_FIFO_CONFIG,    0x4F); // 4 samples avg, FIFO rollover
  writeReg(REG_MODE_CONFIG,    0x03); // SpO2 mode
  writeReg(REG_SPO2_CONFIG,    0x27); // 100Hz, 411us pulse, 4096 ADC range
  writeReg(REG_LED1_PA,        0x24); // Red LED ~7mA
  writeReg(REG_LED2_PA,        0x24); // IR  LED ~7mA
  Serial.println("MAX30102 initialized");
}

float readTemperature() {
  writeReg(REG_TEMP_CONFIG, 0x01); // trigger one-shot temp read
  delay(30);
  int8_t  tempInt  = (int8_t)readReg(REG_TEMP_INTR);
  uint8_t tempFrac = readReg(REG_TEMP_FRAC);
  return tempInt + (tempFrac * 0.0625);
}

// Simple HR estimation from IR FIFO
// Counts peaks in IR signal over a window
int estimateHR() {
  // Read 25 samples from FIFO
  uint32_t samples[25];
  for (int i = 0; i < 25; i++) {
    Wire.beginTransmission(MAX30102_ADDR);
    Wire.write(REG_FIFO_DATA);
    Wire.endTransmission(false);
    Wire.requestFrom(MAX30102_ADDR, 6, true);
    uint32_t red = ((uint32_t)(Wire.read() & 0x03) << 16)
                 | ((uint32_t)Wire.read() << 8)
                 |  (uint32_t)Wire.read();
    uint32_t ir  = ((uint32_t)(Wire.read() & 0x03) << 16)
                 | ((uint32_t)Wire.read() << 8)
                 |  (uint32_t)Wire.read();
    samples[i] = ir;
    delay(10);
  }

  // Find average
  uint32_t avg = 0;
  for (int i = 0; i < 25; i++) avg += samples[i];
  avg /= 25;

  // Count crossings above average (simple peak detect)
  int peaks = 0;
  bool above = false;
  for (int i = 0; i < 25; i++) {
    if (!above && samples[i] > avg + 500) {
      peaks++;
      above = true;
    } else if (samples[i] < avg) {
      above = false;
    }
  }

  // 25 samples at ~10ms each = 250ms window → scale to BPM
  // peaks per 250ms * 240 = BPM
  int bpm = peaks * 240;
  if (bpm < 40 || bpm > 180) return 0; // out of range = invalid
  return bpm;
}

// -------------------- GPS NMEA PARSER -------------------- //
void parseNMEA(String sentence) {
  if (!sentence.startsWith("$GPRMC") && !sentence.startsWith("$GNRMC")) return;

  int idx = 0;
  String parts[12];
  for (int i = 0; i < sentence.length() && idx < 12; i++) {
    if (sentence[i] == ',') { idx++; }
    else { parts[idx] += sentence[i]; }
  }

  if (parts[2] != "A") { gpsFix = false; return; } // V = no fix

  // Latitude
  String rawLat = parts[3];
  String latDir = parts[4];
  if (rawLat.length() > 0) {
    float deg  = rawLat.substring(0, 2).toFloat();
    float mins = rawLat.substring(2).toFloat();
    gpsLat = deg + mins / 60.0;
    if (latDir == "S") gpsLat = -gpsLat;
  }

  // Longitude
  String rawLon = parts[5];
  String lonDir = parts[6];
  if (rawLon.length() > 0) {
    float deg  = rawLon.substring(0, 3).toFloat();
    float mins = rawLon.substring(3).toFloat();
    gpsLon = deg + mins / 60.0;
    if (lonDir == "W") gpsLon = -gpsLon;
  }

  gpsFix = true;
}

void readGPS() {
  while (gpsSerial.available()) {
    char c = gpsSerial.read();
    if (c == '\n') {
      parseNMEA(gpsBuffer);
      gpsBuffer = "";
    } else {
      gpsBuffer += c;
    }
  }
}

// -------------------- SETUP -------------------- //
void setup() {
  Serial.begin(9600);
  Wire.begin();
  gpsSerial.begin(9600);
  delay(1000);

  initMPU();
  initMAX30102();

  Serial.println("READY");
}

// -------------------- LOOP -------------------- //
unsigned long lastSend = 0;

void loop() {
  readGPS(); // continuously drain GPS buffer

  if (millis() - lastSend >= 1000) {
    lastSend = millis();

    readMPU();
    int   bpm  = estimateHR();
    float temp = readTemperature();

    // Build output line
    Serial.print("HR:");    Serial.print(bpm);
    Serial.print(",TEMP:"); Serial.print(temp, 2);
    Serial.print(",AX:");   Serial.print(ax, 3);
    Serial.print(",AY:");   Serial.print(ay, 3);
    Serial.print(",AZ:");   Serial.print(az, 3);

    if (gpsFix) {
      Serial.print(",LAT:"); Serial.print(gpsLat, 6);
      Serial.print(",LON:"); Serial.print(gpsLon, 6);
    } else {
      Serial.print(",LAT:0,LON:0");
    }

    Serial.println(); // end of line
  }
}
