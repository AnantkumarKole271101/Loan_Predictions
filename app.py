import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "naive.pkl", "rb") as f:
    model = pickle.load(f)

# Text choices in LabelEncoder (alphabetical) order. Check these match your notebook.
CHOICES = {
    "person_home_ownership": [("Mortgage", 0), ("Other", 1), ("Own", 2), ("Rent", 3)],
    "loan_intent": [("Debt consolidation", 0), ("Education", 1), ("Home improvement", 2),
                    ("Medical", 3), ("Personal", 4), ("Venture", 5)],
    "previous_loan_defaults_on_file": [("No", 0), ("Yes", 1)],
}

# name: (label, min, max, step, default)
NUMBERS = {
    "person_age": ("Age", 18, 100, 1, 28),
    "person_income": ("Yearly income", 1000, 10000000, 1, 60000),
    "person_emp_exp": ("Work experience (years)", 0, 60, 1, 5),
    "credit_score": ("Credit score", 300, 850, 1, 640),
    "cb_person_cred_hist_length": ("Credit history (years)", 0, 60, 1, 5),
    "loan_amnt": ("Loan amount", 500, 100000, 1, 8000),
    "loan_int_rate": ("Interest rate (%)", 1, 30, 0.01, 11),
}

SECTIONS = {
    "About you": ["person_age", "person_income", "person_emp_exp", "person_home_ownership"],
    "Your credit": ["credit_score", "cb_person_cred_hist_length", "previous_loan_defaults_on_file"],
    "The loan": ["loan_amnt", "loan_int_rate", "loan_intent"],
}
LABELS = {"person_home_ownership": "Home ownership", "loan_intent": "Loan purpose",
          "previous_loan_defaults_on_file": "Previous loan default"}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Check</title>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600&family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --green:#12443a; --mint:#eef4f1; --line:#c9d9d2; --gold:#e9b949; }
  * { box-sizing:border-box; margin:0; }
  body { font-family:'Source Sans 3',sans-serif; background:var(--mint); color:#17241f; }
  header { background:var(--green); color:#fff; padding:40px 16px; text-align:center; }
  h1, h2, .verdict { font-family:'Source Serif 4',serif; }
  h1 { font-size:2.2rem; margin-bottom:8px; }
  main { max-width:760px; margin:28px auto; padding:0 16px; }
  form, .result { background:#fff; border:1px solid var(--line); border-radius:12px; padding:28px; }
  fieldset { border:0; padding:0; margin-bottom:28px; }
  legend { font:600 1.3rem 'Source Serif 4',serif; color:var(--green); width:100%;
           border-bottom:2px solid var(--line); padding-bottom:6px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  label { display:block; font-weight:600; margin-bottom:5px; }
  input, select { width:100%; padding:11px; font:inherit; background:#fff;
                  border:1px solid var(--line); border-radius:8px; }
  :focus-visible { outline:3px solid var(--gold); outline-offset:1px; }
  button { width:100%; padding:14px; font:600 1.1rem 'Source Sans 3',sans-serif; color:#fff;
           background:var(--green); border:0; border-radius:8px; cursor:pointer; }
  .result { margin-bottom:20px; border-left:10px solid var(--green); }
  .result.no { border-left-color:#a83b2d; }
  .verdict { font-size:1.8rem; margin-bottom:6px; }
  .error { color:#8a1c12; margin-bottom:20px; font-weight:600; }
  @media (max-width:560px) { .grid { grid-template-columns:1fr; } form, .result { padding:20px; } }
</style>
</head>
<body>
<header>
  <h1>Loan Approval Check</h1>
  <p>Fill in your details to see what the model predicts.</p>
</header>
<main>
  {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
  {% if result %}
  <section id="result" class="result {{ '' if result.approved else 'no' }}">
    <p class="verdict">{{ 'Likely to be approved' if result.approved else 'Likely to be declined' }}</p>
    <p>Model's approval score: <strong>{{ result.score }}%</strong>. This is a demo estimate, not a lender's decision.</p>
  </section>
  {% endif %}
  <form method="post" action="/#result">
    {% for title, names in sections.items() %}
    <fieldset>
      <legend>{{ title }}</legend>
      <div class="grid">
      {% for n in names %}
        <div>
        {% if n in choices %}
          <label for="{{ n }}">{{ labels[n] }}</label>
          <select id="{{ n }}" name="{{ n }}">
            {% for text, code in choices[n] %}
            <option value="{{ code }}" {{ 'selected' if values.get(n) == code|string }}>{{ text }}</option>
            {% endfor %}
          </select>
        {% else %}
          {% set label, low, high, step, default = numbers[n] %}
          <label for="{{ n }}">{{ label }}</label>
          <input type="number" id="{{ n }}" name="{{ n }}" min="{{ low }}" max="{{ high }}"
                 step="{{ step }}" value="{{ values.get(n, default) }}" required>
        {% endif %}
        </div>
      {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <button type="submit">Check approval</button>
  </form>
</main>
</body>
</html>"""


def read_inputs(form):
    row = {}
    for name, (label, low, high, _, _) in NUMBERS.items():
        value = float(form[name])
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        row[name] = value
    for name, options in CHOICES.items():
        value = int(form[name])
        if value not in [code for _, code in options]:
            raise ValueError(f"Choose a valid option for {LABELS[name].lower()}.")
        row[name] = value
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    return pd.DataFrame([row])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            data = read_inputs(request.form)
            score = model.predict_proba(data)[0][list(model.classes_).index(1)]
            result = {"approved": model.predict(data)[0] == 1, "score": round(score * 100, 1)}
        except (KeyError, ValueError) as e:
            error = f"Check your inputs. {e}"
    return render_template_string(PAGE, sections=SECTIONS, choices=CHOICES, numbers=NUMBERS,
                                  labels=LABELS, values=request.form,
                                  result=result, error=error)


if __name__ == "__main__":
    app.run(debug=False)
