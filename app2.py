from flask import Flask, render_template, request
from transformers import pipeline
import torch

app = Flask(__name__)

# Detect device (GPU if available else CPU)
device = 0 if torch.cuda.is_available() else -1

# ------------------ TRANSLATION ------------------
translator_en_fr = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-en-fr",
    device=device
)

translator_en_hi = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-en-hi",
    device=device
)

# ------------------ TEXT GENERATION ------------------
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=device
)

@app.route("/", methods=["GET", "POST"])
def index():
    output = ""

    if request.method == "POST":
        text = request.form.get("text")
        task = request.form.get("task")

        if text and task:

            # -------- Translation --------
            if task == "en_fr":
                result = translator_en_fr(text)
                output = result[0]["translation_text"]

            elif task == "en_hi":
                result = translator_en_hi(text)
                output = result[0]["translation_text"]

            # -------- Text Generation --------
            elif task == "generate":

                # ✅ FLAN works best in Question/Answer format
                prompt = f"Question: {text}\nAnswer:"

                result = generator(
                    prompt,
                    max_new_tokens=200,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    repetition_penalty=1.2
                )

                output = result[0]["generated_text"].strip()

    return render_template("index.html", output=output)


if __name__ == "__main__":
    app.run(debug=False)