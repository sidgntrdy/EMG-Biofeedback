import serial
import csv
import time

# CONFIGURATION
serial_port = '/dev/tty.usbserial-A5069RR4'  # Change this to your Arduino port (e.g., '/dev/ttyUSB0' on Mac)
baud_rate = 115200
output_file = 'emg_session.csv'

# Connect to Serial
ser = serial.Serial(serial_port, baud_rate)
print(f"Connected to {serial_port}. Saving to {output_file}...")

# Open the CSV file
with open(output_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write the Header
    writer.writerow(["Timestamp", "Raw", "Clean_EMG"])

    try:
        while True:
            if ser.in_waiting > 0:
                # Read line from Arduino
                line = ser.readline().decode('utf-8').strip()
                
                # The line format is: "Raw_Signal:512,Muscle_Envelope:520"
                # We need to parse this string to get just the numbers
                try:
                    parts = line.split(',')
                    raw_val = parts[0].split(':')[1]
                    env_val = parts[1].split(':')[1]
                    
                    # Get current time
                    timestamp = time.time()
                    
                    # Write to CSV
                    writer.writerow([timestamp, raw_val, env_val])
                    print(f"Logged: {raw_val}, {env_val}")
                    
                except IndexError:
                    pass # Ignore incomplete lines that sometimes happen on startup
                    
    except KeyboardInterrupt:
        print("\nRecording stopped by user.")
        ser.close()
