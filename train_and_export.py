import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import DoubleTensorType
import onnxmltools

# Generate dummy data for liquidity fragmentation
def generate_dummy_liquidity_data(n_samples=1000):
    np.random.seed(42)
    data = {
        'num_pools': np.random.randint(3, 35, n_samples),
        'num_dexes': np.random.randint(2, 12, n_samples),
        'avg_pool_size_usd': np.random.uniform(5000, 2500000, n_samples),
        'largest_pool_share': np.random.uniform(0.08, 0.85, n_samples),
        'price_impact_10k_usd': np.random.uniform(0.001, 0.18, n_samples),
        'cross_dex_spread': np.random.uniform(0.0005, 0.045, n_samples),
        'total_liquidity_usd': np.random.uniform(20000, 15000000, n_samples),
        'pool_age_days': np.random.randint(5, 180, n_samples),
    }
    # Fragmentation score (higher = more fragmented)
    fragmentation = (data['num_pools'] * 2.8 + data['num_dexes'] * 18 +
                     data['price_impact_10k_usd'] * 450 - data['largest_pool_share'] * 65 +
                     data['cross_dex_spread'] * 1200)
    data['fragmentation_score'] = np.clip(fragmentation + np.random.normal(0, 25, n_samples), 15, 92)
    return pd.DataFrame(data)

df = generate_dummy_liquidity_data()
features = ['num_pools', 'num_dexes', 'avg_pool_size_usd', 'largest_pool_share',
            'price_impact_10k_usd', 'cross_dex_spread', 'total_liquidity_usd',
            'pool_age_days']

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42))
])

pipeline.fit(df[features], df['fragmentation_score'])

joblib.dump(pipeline, 'liquidity_fragmentation_pipeline.pkl')

n_features = len(features)
initial_type = [('float_input', DoubleTensorType([None, n_features]))]
onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=17)
onnxmltools.utils.save_model(onnx_model, 'liquidity_fragmentation_scorer.onnx')

print("✅ Liquidity Fragmentation Scorer trained and exported successfully!")
print("ONNX file created: liquidity_fragmentation_scorer.onnx")
print("Example predictions:", pipeline.predict(df[features][:5]))