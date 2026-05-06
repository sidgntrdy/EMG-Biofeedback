import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data
# Make sure the filename matches what you saved earlier
filename = 'march_2_data/emg_legexten_set1_77kg.csv'

try:
    df = pd.read_csv(filename)
except FileNotFoundError:
    print(f"Error: Could not find {filename}. Make sure it is in the same folder.")
    exit()

# 2. Setup the Plot
plt.figure(figsize=(12, 6)) # Size: 12 inches wide, 6 inches tall

# 3. Plot the Raw Signal (Background)
# We use alpha=0.5 to make it semi-transparent so the envelope stands out
plt.plot(df['Timestamp'], df['Raw'], 
         label='Raw EMG', 
         color='steelblue', 
         alpha=0.4, 
         linewidth=1)

# 4. Plot the Envelope (Foreground)
plt.plot(df['Timestamp'], df['Clean_EMG'], label='clean', color='green', linewidth=2)
# 5. Formatting
plt.title('EMG Signal Analysis', fontsize=16)
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Signal Strength (ADC Value)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper right')

# Optional: Zoom in on a specific section if the graph is too long
# plt.xlim(10, 20) # Uncomment to view only seconds 10 to 20

# 6. Show the plot
plt.tight_layout()
plt.show()

plt.savefig('march_2_data/emg_legexten_set1_77kg_graph.png')
