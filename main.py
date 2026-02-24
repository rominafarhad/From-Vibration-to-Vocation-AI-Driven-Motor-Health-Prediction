import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.fft import fft, fftfreq

# 1. Setup Simulation Parameters
fs = 1000  # Sampling frequency (Hz)
t = np.linspace(0, 1, fs)  # Time vector for 1 second

# 2. Generate Vibration Signals
# Healthy Motor: Pure 50Hz sine wave representing normal rotation
healthy_signal = np.sin(2 * np.pi * 50 * t)

# Faulty Motor: 50Hz fundamental + 120Hz Bearing Fault component + Random Noise
# The 120Hz component simulates a specific mechanical defect
faulty_signal = healthy_signal + 0.5 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.random.normal(size=fs)

# 3. FFT Calculation (Frequency Domain Analysis)
def perform_fft(signal, fs):
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    # Normalize amplitude for better visualization
    amplitude = 2.0/n * np.abs(yf[0:n//2])
    return xf, amplitude

xf, yf_healthy = perform_fft(healthy_signal, fs)
xf, yf_faulty = perform_fft(faulty_signal, fs)

# 4. Export Data to Excel
# Creating a structured report of the raw vibration data
report_data = pd.DataFrame({
    'Time_seconds': t,
    'Healthy_Amplitude': healthy_signal,
    'Faulty_Amplitude': faulty_signal
})
report_data.to_excel("vibration_data_report.xlsx", index=False)
print("Step 1: Data successfully exported to 'vibration_data_report.xlsx'")

# 5. Visualization and Plotting
plt.figure(figsize=(12, 10))

# Subplot 1: Time Domain Signal
plt.subplot(2, 1, 1)
plt.plot(t[:100], healthy_signal[:100], label='Healthy State', color='blue', linewidth=1.5)
plt.plot(t[:100], faulty_signal[:100], label='Faulty State', color='orange', alpha=0.8)
plt.title("Time Domain: Motor Vibration Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5)

# Subplot 2: Frequency Domain (FFT Analysis)
plt.subplot(2, 1, 2)
plt.plot(xf, yf_healthy, label='Healthy (50Hz peak)', color='blue')
plt.plot(xf, yf_faulty, label='Faulty (Note the 120Hz fault peak!)', color='red', alpha=0.8)
plt.title("Frequency Domain: FFT Spectrum Analysis")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 250)  # Focus on the relevant frequency range
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

# 6. Save Plot and Show Output
plt.savefig("motor_fault_analysis_report.png", dpi=300)
print("Step 2: Plot saved as 'motor_fault_analysis_report.png'")
print("Step 3: Displaying interactive plot...")

# Display the window
plt.show()