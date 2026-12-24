import pandas as pd
df = pd.read_csv("data/reddit_data.csv")
print("مقادیر منحصر به فرد در ستون topic:")
print(df['topic'].unique())
