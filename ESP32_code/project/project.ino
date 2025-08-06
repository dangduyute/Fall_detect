#include <MAX30105.h>
#include <heartRate.h>
#include <spo2_algorithm.h>

// ============ FINAL CODE: MPU6050 + MAX30105 + MLX90614 + Firebase + AI FALL DETECTION ============
#define BLYNK_TEMPLATE_ID "TMPL6SW0dqH9J"
#define BLYNK_TEMPLATE_NAME "Project1"
#define BLYNK_AUTH_TOKEN "xK0vy3ojBbq8p2JdZH59S8B0Gy-8swU-"
#include <Wire.h>
#include <WiFi.h>
#include <FirebaseESP32.h>
#include "MPU6050.h"
#include "MAX30105.h"
#include "spo2_algorithm.h"
#include <Adafruit_MLX90614.h>
#include "model4.h"
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "heartRate.h"
#include <BlynkSimpleEsp32.h>
#include "Protocentral_MAX30205.h"
MAX30205 tempSensor;
const byte RATE_SIZE = 4;
byte rates[RATE_SIZE];
byte rateSpot = 0;
long lastBeat = 0;
float beatsPerMinute;
int beatAvg;
#define WIFI_SSID "BS12 0804"
#define WIFI_PASSWORD "79797979"
FirebaseData firebaseData;
FirebaseAuth auth;
FirebaseConfig config;
#define BUZZER_PIN 12

MPU6050 mpu;
MAX30105 particleSensor;
Adafruit_MLX90614 mlx = Adafruit_MLX90614();
#define TEMP_HIGH_THRESHOLD 38.0
#define TEMP_LOW_THRESHOLD 33.0
#define SPO2_LOW_THRESHOLD 95
#define HR_HIGH_THRESHOLD 120
#define HR_LOW_THRESHOLD 40
// ================= TENSORFLOW LITE =================
#define SEQ_LEN 600
#define N_FEATURES 6
unsigned long systemStartTime = 0;
const tflite::Model* model = tflite::GetModel(model4_data);
tflite::AllOpsResolver resolver;
constexpr int kTensorArenaSize = 110 * 1024;
uint8_t* tensor_arena = nullptr;
tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;
float (*sequence)[N_FEATURES] = nullptr;

const float acc_threshold = 1.2;
const float gyro_threshold = 150.0;
bool isCollecting = false;
enum SensorMode {
  MODE_REALTIME_HR,
  MODE_SPO2,
  MODE_IDLE
};

SensorMode currentMode = MODE_REALTIME_HR;
unsigned long modeStartTime = 0;

uint32_t irBuffer[100];
uint32_t redBuffer[100];
int32_t spo2 = 0, heartRate = 0;
int8_t validSPO2 = 0, validHeartRate = 0;
int spo2SampleIndex = 0;
bool isSpO2Done = false;

unsigned long lastMotionCheck = 0;
unsigned long lastHeartRateCheck = 0;
unsigned long lastSpO2Check = 0;
unsigned long lastTempCheck = 0;

const unsigned long motionCheckInterval = 100;
const unsigned long tempCheckInterval = 5000;

void setup() {
  Serial.begin(115200);
  Wire.begin(9, 8);
  Wire1.begin(6, 7);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW); 
  mpu.initialize();
  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_16);
  mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_2000);
  
  particleSensor.begin(Wire1, I2C_SPEED_FAST);
  particleSensor.setup();
  particleSensor.setPulseAmplitudeRed(0x0A);
  tempSensor.scanAvailableSensors();
  
  tempSensor.begin();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
  sequence = (float(*)[N_FEATURES])heap_caps_malloc(sizeof(float) * SEQ_LEN * N_FEATURES, MALLOC_CAP_SPIRAM);
  if (!tensor_arena || !sequence) { Serial.println("Memory allocation failed!"); while (1); }
  interpreter = new tflite::MicroInterpreter(model, resolver, tensor_arena, kTensorArenaSize);
  if (interpreter->AllocateTensors() != kTfLiteOk) { Serial.println("Tensor allocation failed!"); while (1); }
  input = interpreter->input(0);
  output = interpreter->output(0);
  Blynk.begin(BLYNK_AUTH_TOKEN, WIFI_SSID, WIFI_PASSWORD);
  Blynk.virtualWrite(V3,"normal");
  Serial.println("Setup complete!\nPlace finger on sensor for heart rate...");
  systemStartTime = millis();
}

void manageSensorModes() {
  unsigned long now = millis();
  switch (currentMode) {
    case MODE_REALTIME_HR:
      if (now - modeStartTime > 5000) {
        currentMode = MODE_SPO2;
        modeStartTime = now;
        spo2SampleIndex = 0;
        isSpO2Done = false;
        particleSensor.setup(60, 4, 2, 200, 411, 4096);
        Serial.println(" Switching to SpO2 mode...");
      }
      break;
    case MODE_SPO2:
      if (isSpO2Done) {
        currentMode = MODE_IDLE;
        modeStartTime = now;
        isSpO2Done = false;
        Serial.println("Switching to idle mode...");
      }
      break;
    case MODE_IDLE:
      if (now - modeStartTime > 2000) {
        currentMode = MODE_REALTIME_HR;
        modeStartTime = now;
        particleSensor.setup();
        particleSensor.setPulseAmplitudeRed(0x0A);
        Serial.println("Switching to real-time heart rate mode...");
      }
      break;
    defalut:
      currentMode = MODE_IDLE;
      break;
  }
}

void checkMotionAndStartCollection() {
  unsigned long now = millis();
  if (!isCollecting && now - lastMotionCheck > motionCheckInterval) {
    int16_t ax, ay, az, gx, gy, gz;
    mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
    float accX = ax / 2048.0f, accY = ay / 2048.0f, accZ = az / 2048.0f;
    float gyroX = gx / 16.4f, gyroY = gy / 16.4f, gyroZ = gz / 16.4f;
    if (abs(accX) > acc_threshold || abs(accY) > acc_threshold || abs(accZ) > acc_threshold ||
        abs(gyroX) > gyro_threshold || abs(gyroY) > gyro_threshold || abs(gyroZ) > gyro_threshold) {
      Serial.println("Motion detected - collecting AI data!");
      isCollecting = true;
    }
    lastMotionCheck = now;
  }
}

void collectDataForAI() {
  if (!isCollecting) return;
  for (int i = 0; i < SEQ_LEN; i++) {
    int16_t ax, ay, az, gx, gy, gz;
    mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
    sequence[i][0] = ax / 2048.0f;
    sequence[i][1] = ay / 2048.0f;
    sequence[i][2] = az / 2048.0f;
    sequence[i][3] = gx / 16.4f;
    sequence[i][4] = gy / 16.4f;
    sequence[i][5] = gz / 16.4f;
    delay(5);
  }
  for (int i = 0; i < SEQ_LEN; i++)
    for (int j = 0; j < N_FEATURES; j++)
      input->data.f[i * N_FEATURES + j] = sequence[i][j];
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Model error!");
    return;
  }
  float result = output->data.f[0];
  Serial.printf("AI Result: %.3f\n", result);

  if (result > 0.5f) {
  Serial.println("FALL DETECTED!");
  Blynk.virtualWrite(V3, "fall");
  digitalWrite(BUZZER_PIN, HIGH);
  while(1){
  Blynk.logEvent("warning","Phát hiện té ngã");}
  
} else {
  Serial.println("No fall detected.");
  Blynk.virtualWrite(V3, "normal");
}
  isCollecting = false;
}

void checkRealtimeHeartRate() {
  if (currentMode != MODE_REALTIME_HR) return;
  unsigned long now = millis();
  long irValue = particleSensor.getIR();
  if (irValue < 50000) return;
  if (checkForBeat(irValue)) {
    long delta = now - lastBeat;
    lastBeat = now;
    beatsPerMinute = 60 / (delta / 1000.0);
    if (beatsPerMinute > 20 && beatsPerMinute < 255) {
      rates[rateSpot++] = (byte)beatsPerMinute;
      rateSpot %= RATE_SIZE;
      long total = 0;
      for (byte i = 0; i < RATE_SIZE; i++) total += rates[i];
      beatAvg = total / RATE_SIZE;
      Serial.printf("BPM: %.1f | Avg: %d\n", beatsPerMinute, beatAvg);
      Blynk.virtualWrite(V0, beatAvg);
    }
  }
}

void updateSpO2Measurement() {
  if (currentMode != MODE_SPO2) return;
  unsigned long now = millis();
  particleSensor.check();
  if (particleSensor.available()) {
    redBuffer[spo2SampleIndex] = particleSensor.getRed();
    irBuffer[spo2SampleIndex] = particleSensor.getIR();
    particleSensor.nextSample();
    Serial.printf("SpO2 sample: %d/100\n", spo2SampleIndex + 1);
    spo2SampleIndex++;
    if (spo2SampleIndex >= 100) {
      maxim_heart_rate_and_oxygen_saturation(irBuffer, 100, redBuffer, &spo2, &validSPO2, &heartRate, &validHeartRate);
      if (validSPO2) {
        updateTemperature();
        Serial.printf("SpO2: %ld%% \n", spo2);
        Blynk.virtualWrite(V1, spo2);
      } else {
        Serial.println("Invalid SpO2 reading");
      }
      isSpO2Done = true;
      spo2SampleIndex = 0;
    }
  }
}

void updateTemperature() {
  float temp = tempSensor.getTemperature();
  Serial.printf("Body Temperature (MAX30205): %.2f°C\n", temp);
  Blynk.virtualWrite(V2, temp);
}
 void checkVitalSignsAlerts() {
  // Nhịp tim
  if (beatAvg > 0 && (beatAvg < HR_LOW_THRESHOLD || beatAvg > HR_HIGH_THRESHOLD)) {
    Serial.println("WARNING: Abnormal Heart Rate!");
    Blynk.logEvent("warning", "Cảnh báo: Nhịp tim bất thường");
  }

  // Nhiệt độ
  float temp = tempSensor.getTemperature();
  if (temp < TEMP_LOW_THRESHOLD || temp > TEMP_HIGH_THRESHOLD) {
    Serial.println(" WARNING: Abnormal Temperature!");
    Blynk.logEvent("warning", "Cảnh báo: Nhiệt độ cơ thể bất thường");
  
  }

  // SpO2
  if (spo2 > 0 && spo2 < SPO2_LOW_THRESHOLD) {
    Serial.println("WARNING: Low SpO2!");
    Blynk.logEvent("warning", "Cảnh báo: Nồng độ oxy trong máu thấp");
  }
}



void loop() {
  Blynk.run();
 manageSensorModes();
  checkMotionAndStartCollection();
  collectDataForAI();
  checkRealtimeHeartRate();
  updateSpO2Measurement();
  if (millis() - systemStartTime > 30000) {
   checkVitalSignsAlerts();
 }
}
