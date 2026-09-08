import pandas as pd
df = pd.read_parquet("output/steel_foundry_dataset_20260821_174720.parquet")
print(df.columns.tolist())
