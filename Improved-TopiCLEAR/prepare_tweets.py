import pandas as pd
from pathlib import Path

# تنظیم مسیرها
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "tweet"
OUTPUT_FILE = OUTPUT_DIR / "tweet.csv"

def combine_tweets():
    # ایجاد پوشه خروجی اگر وجود ندارد
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # لیست فایل‌های Parquet شما
    files = ["0000.parquet", "0000 (1).parquet", "0000 (2).parquet"]
    all_dfs = []
    
    for f_name in files:
        f_path = DATA_DIR / f_name
        if f_path.exists():
            df = pd.read_parquet(f_path)
            # فقط ستون‌های مورد نیاز را برمی‌داریم
            standard_df = df[['text', 'label']].copy()
            all_dfs.append(standard_df)
            print(f"✅ فایل {f_name} با {len(df)} ردیف بارگذاری شد.")
        else:
            print(f"❌ فایل {f_name} در مسیر {DATA_DIR} پیدا نشد!")

    if all_dfs:
        # ترکیب همه دیتافریم‌ها
        combined_df = pd.concat(all_dfs, ignore_index=True)
        
        # تمیزکاری نهایی (حذف فضاهای خالی)
        combined_df['text'] = combined_df['text'].astype(str).str.strip()
        
        # ذخیره به صورت CSV
        combined_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
        
        print("\n" + "="*30)
        print(f"🚀 موفقیت! فایل نهایی ایجاد شد:")
        print(f"📍 مسیر: {OUTPUT_FILE}")
        print(f"📊 تعداد کل ردیف‌ها: {len(combined_df):,}")
        print("="*30)
    else:
        print("هیچ فایلی برای ترکیب پیدا نشد.")

if __name__ == "__main__":
    combine_tweets()
