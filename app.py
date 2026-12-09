import joblib
import gradio as gr
model = joblib.load("/content/model.pkl")
cv = joblib.load("/content/cv.pkl")
def predict(headline):
    q = cv.transform([headline])
    pred = model.predict(q)[0]
    return pred
iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
