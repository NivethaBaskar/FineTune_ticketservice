from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
import zipfile
from pathlib import Path

app = Flask(__name__)

# ── Model path config ────────────────────────────────────────────────────────
ZIPPED_MODEL = Path.home() / "Downloads" / "fine_tuned_model.zip"
_model_path  = Path(__file__).resolve().parent / "fine_tuned_model"
MODEL_DIR    = _model_path.as_posix()   # forward-slash string — transformers requires this on Windows


def extract_model_if_needed():
    """Extract the zipped model to the local directory on first run."""
    if not _model_path.is_dir():
        if not ZIPPED_MODEL.is_file():
            raise FileNotFoundError(
                f"Model zip not found at: {ZIPPED_MODEL}\n"
                "Place fine_tuned_model.zip in your Downloads folder and restart."
            )
        print(f"[INFO] Extracting model from {ZIPPED_MODEL} -> {MODEL_DIR} ...")
        _model_path.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIPPED_MODEL, "r") as z:
            z.extractall(_model_path)   # extract directly INTO the model dir
        print("[INFO] Extraction complete.")
    else:
        print(f"[INFO] Using existing model at: {MODEL_DIR}")

# ── Load model at startup ────────────────────────────────────────────────────
extract_model_if_needed()

print("[INFO] Loading tokenizer and model …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)
print("[INFO] Model ready.")

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Fine-tuned model API is running."})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    if not data or "text" not in data:
        return jsonify({"error": "Request body must be JSON with a 'text' field."}), 400

    prompt = f"""### Instruction:
Classify and reply

### Input:
{data['text']}

### Response:
"""

    result = pipe(
        prompt,
        max_new_tokens=100,
        do_sample=False,          # deterministic output
        pad_token_id=tokenizer.eos_token_id,
    )

    generated = result[0]["generated_text"]

    # Return only the part after "### Response:" to keep the reply clean
    response_marker = "### Response:"
    if response_marker in generated:
        reply = generated.split(response_marker, 1)[-1].strip()
    else:
        reply = generated.strip()

    return jsonify({
        "input": data["text"],
        "response": reply,
        "full_output": generated,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
