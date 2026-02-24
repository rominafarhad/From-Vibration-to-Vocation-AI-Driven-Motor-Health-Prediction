import pandas as pd
import numpy as np

def generate_vibration_file():
    # Simulation settings
    fs = 1000  # 1000 samples per second
    t = np.linspace(0, 1, fs)
    
    # Simulating Real-world vibration: 50Hz (Motor) + 120Hz (Fault) + Noise
    vibration = (np.sin(2 * np.pi * 50 * t) + 
                 0.4 * np.sin(2 * np.pi * 120 * t) + 
                 np.random.normal(0, 0.2, fs))

    # Save to CSV
    df = pd.DataFrame({'time_s': t, 'amplitude': vibration})
    df.to_csv('motor_raw_data.csv', index=False)
    print("✅ Success: 'motor_raw_data.csv' has been generated.")

if __name__ == "__main__":
    generate_vibration_file()