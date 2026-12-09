from pathlib import Path

import gradio as gr
import joblib

app_dir = Path(__file__).resolve().parent
model = joblib.load(app_dir / "model.pkl")
cv = joblib.load(app_dir / "cv.pkl")


def predict(headline):
    q = cv.transform([headline])
    return str(model.predict(q)[0])


iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
