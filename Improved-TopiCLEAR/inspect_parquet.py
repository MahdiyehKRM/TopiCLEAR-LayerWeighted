import pandas as pd
from pathlib import Path

# مسیر پوشه‌ای که فایل‌ها در آن هستند
data_dir = Path("C:/Improved-TopiCLEAR/Improved-TopiCLEAR/data") # مسیر را اگر متفاوت است اصلاح کنید

files = ["0000.parquet", "0000 (1).parquet", "0000 (2).parquet"]

for f_name in files:
    f_path = data_dir / f_name
    if f_path.exists():
        print(f"\n--- بررسی فایل: {f_name} ---")
        df = pd.read_parquet(f_path)
        print(f"ستون‌ها: {df.columns.tolist()}")
        print(f"تعداد ردیف‌ها: {len(df)}")
        print("نمونه داده:")
        print(df[['text', 'label']].head() if 'text' in df.columns else df.head(2))
    else:
        print(f"فایل {f_name} پیدا نشد.")
