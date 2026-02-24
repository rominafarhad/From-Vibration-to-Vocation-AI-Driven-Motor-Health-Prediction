import numpy as np
import pandas as pd

def create_massive_dataset():
    data_list = []
    for i in range(100):
        is_faulty = i >= 50 # نیمه دوم دیتاها خراب هستند
        fs = 1000
        t = np.linspace(0, 1, fs)
        
        # فرکانس اصلی موتور
        signal = np.sin(2 * np.pi * 50 * t) 
        
        if is_faulty:
            # اضافه کردن لرزش شدید در فرکانس خطا
            signal += 0.5 * np.sin(2 * np.pi * 120 * t)
        
        # اضافه کردن نویز تصادفی محیط
        signal += np.random.normal(0, 0.2, fs)
        
        # استخراج ویژگی (Feature Extraction)
        # هوش مصنوعی به جای کل نمودار، این ۳ عدد را تحلیل می‌کند
        rms = np.sqrt(np.mean(signal**2))
        peak = np.max(np.abs(signal))
        std = np.std(signal)
        
        data_list.append([rms, peak, std, 1 if is_faulty else 0])
    
    df = pd.DataFrame(data_list, columns=['RMS', 'Peak', 'STD', 'Label'])
    df.to_csv('motor_training_data.csv', index=False)
    print("✅ Dataset with 100 samples created!")

create_massive_dataset()