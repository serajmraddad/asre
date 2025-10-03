from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import io
import base64

# ========================
# 1. تحميل النموذج والمشفّر
# ========================
model = joblib.load("lightgbm_model.pkl")
le = joblib.load("label_encoder.pkl")
features = ['koi_period', 'koi_duration', 'koi_prad', 'koi_depth']

# ========================
# 2. إنشاء API
# ========================
app = FastAPI(title="Exoplanets LightGBM API")

# نموذج البيانات المطلوبة من المستخدم
class PredictRequest(BaseModel):
    koi_period: float
    koi_duration: float
    koi_prad: float | None = None
    koi_depth: float

# ========================
# 3. نقطة النهاية للتنبؤ
# ========================
@app.post("/predict")
def predict(request: PredictRequest):
    X_input = pd.DataFrame([[request.koi_period, request.koi_duration, request.koi_prad, request.koi_depth]],
                           columns=features)
    probs = model.predict_proba(X_input)[0]
    results = {le.classes_[i]: float(probs[i]) for i in range(len(probs))}
    
    # تحويل الرسم البياني إلى Base64
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(le.classes_, probs, color='skyblue')
    ax.set_ylabel("احتمال")
    ax.set_title("احتمالات النموذج")
    ax.set_ylim([0,1])
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    
    return {"predictions": results, "plot": img_base64}
