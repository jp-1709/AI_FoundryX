import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df = pd.read_parquet("output/steel_foundry_dataset_20260821_174720.parquet")
from phase_b_trainer import build_feature_matrix, ENERGY_LEAKAGE_COLS, impute_features

X, y = build_feature_matrix(df, "total_power_consumed", ENERGY_LEAKAGE_COLS)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_imp, X_test_imp = impute_features(X_train, X_test)

xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train_imp, y_train)
p1 = xgb.predict(X_test_imp)
print("Standard XGB R2:", r2_score(y_test, p1))

ttr = TransformedTargetRegressor(
    regressor=XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42),
    transformer=QuantileTransformer(output_distribution="normal", n_quantiles=1000)
)
ttr.fit(X_train_imp, y_train)
p2 = ttr.predict(X_test_imp)
print("TTR XGB R2:", r2_score(y_test, p2))
