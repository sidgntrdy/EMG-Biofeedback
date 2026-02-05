#include <Adafruit_NeoPixel.h>

// --- HARDWARE CONFIGURATION ---
#define LED_PIN    2    // Digital Pin connected to LED strip
#define LED_COUNT  49     // Total LEDs on your strip
#define INPUT_PIN  A2    // Analog Pin connected to EMG circuit

// Create the LED object
Adafruit_NeoPixel strip(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);

// --- CALIBRATION (YOU MUST TUNE THESE) ---
// Open Serial Plotter first to see your "Envelope" values.
// Set signalMin to your RELAXED value.
// Set signalMax to your FLEXED value.
int signalMin = 760;    
int signalMax = 400;  

// --- SMOOTHING VARIABLES ---
float smoothedValue = 0;
float alpha = 0.1;   // 0.05 = Very smooth (less twitchy), 0.1 = More responsive

void setup() {
  // 1. Initialize Serial for Plotting
  Serial.begin(115200); 
  
  // 2. Initialize LEDs
  strip.begin();           
  strip.show();            // Turn everything OFF initially
  strip.setBrightness(40); // CRITICAL: Keep low (max 255) to avoid crashing Arduino
}

void loop() {
  // --- STEP 1: READ & PROCESS ---
  int rawValue = analogRead(INPUT_PIN);

  // Apply Exponential Moving Average (EMA)
  smoothedValue = (alpha * rawValue) + ((1 - alpha) * smoothedValue);

  // --- STEP 2: SERIAL PLOTTER OUTPUT ---
  Serial.print("Raw_Signal:");
  Serial.print(rawValue);
  Serial.print(",");
  Serial.print("Muscle_Envelope:");
  Serial.println(smoothedValue);

  // --- STEP 3: LED VISUALIZATION ---
  // Map the smoothed value to the number of LEDs (0 to 24)
  int ledLevel = map((int)smoothedValue, signalMin, signalMax, 0, LED_COUNT);
  
  // Constrain ensures we don't try to light up LED #25 (which doesn't exist)
  ledLevel = LED_COUNT - constrain(ledLevel, 0, LED_COUNT) - 1;

  // Update every pixel
  for(int i = 0; i < LED_COUNT; i++) {
    if(i % 7 ==0){
      strip.setPixelColor(i, strip.Color(63, 0, 63)); 
    }
    else {
      strip.setPixelColor(i, strip.Color(0, 0, 0)); 
    }
  }
    // If this LED is below the current signal level, turn it ON
    // if(i < ledLevel) {
      // Determine Color based on position

      if(ledLevel < LED_COUNT * 0.2) {
        // Bottom 50%: GREEN
        strip.setPixelColor(ledLevel, strip.Color(255, 0, 0)); 
      } 
      else if(ledLevel < LED_COUNT * 0.8) {
        // Middle 30%: YELLOW
        strip.setPixelColor(ledLevel, strip.Color(255, 255, 0)); 
      } 
      else {
        // Top 20% (Peaking): RED
        strip.setPixelColor(ledLevel, strip.Color(0, 255, 0)); 
      }
    // } 
    // else {
    //   // If above the level, turn OFF
    //   strip.setPixelColor(i, 0); 
    // }
  // }

  strip.show(); // Push new colors to strip

  delay(1); // Small delay to stabilize loop (~1000Hz effective rate, better for emg)
}