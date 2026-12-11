"""
Explainability prototype for liver disease risk (UCI ILPD-trained models).
Research prototype only - NOT a diagnostic tool.

Run:   streamlit run app.py
Study: STUDY_MODE=1 streamlit run app.py     (adds a questionnaire that saves to study_responses.csv)
"""
import os
import random
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

st.set_page_config(page_title="Liver risk: SHAP vs LIME (research prototype)", layout="wide")

ARTIFACT = Path(os.environ.get("ARTIFACT_PATH", "honest_model_artifact.joblib"))
STUDY_MODE = os.environ.get("STUDY_MODE", "0") == "1"
RESPONSES = Path(os.environ.get("RESPONSES_PATH", "study_responses.csv"))

LABELS = {
    "Age": "Age (years)", "TB": "Total bilirubin (mg/dL)", "DB": "Direct bilirubin (mg/dL)",
    "ALP": "Alkaline phosphatase (IU/L)", "ALT": "ALT / Sgpt (IU/L)", "AST": "AST / Sgot (IU/L)",
    "TP": "Total proteins (g/dL)", "ALB": "Albumin (g/dL)", "AGR": "Albumin/globulin ratio", "Male": "Sex (male)",
}
RANGES = {  # (min, max, step)
    "Age": (1.0, 100.0, 1.0), "TB": (0.1, 80.0, 0.1), "DB": (0.05, 25.0, 0.1), "ALP": (20.0, 2500.0, 1.0),
    "ALT": (5.0, 2500.0, 1.0), "AST": (5.0, 5000.0, 1.0), "TP": (2.0, 10.0, 0.1), "ALB": (0.5, 6.0, 0.1),
    "AGR": (0.1, 3.5, 0.01),
}


@st.cache_resource
def load_artifact():
    if not ARTIFACT.exists():
        return None
    return joblib.load(ARTIFACT)


art = load_artifact()
if art is None:
    st.error(f"Model file not found: {ARTIFACT}. Put honest_model_artifact.joblib next to app.py "
             "or set ARTIFACT_PATH.")
    st.stop()

XCOLS, NUM = art["XCOLS"], art["NUM"]
MODEL_NAMES = {"lgbm": "LightGBM", "lr": "Logistic Regression"}


# ----------------------------- model helpers -----------------------------
def proba(b, X):
    if b["kind"] == "lr":
        return b["model"].predict_proba(b["scaler"].transform(X))
    return b["model"].predict_proba(X)


def shap_for(b, X):
    """Return (attributions in log-odds, baseline probability)."""
    if b["kind"] == "lr":  # exact linear SHAP; features are centred by the scaler
        phi = b["scaler"].transform(X) * b["model"].coef_[0]
        base_logit = float(b["model"].intercept_[0])
        return phi[0], 1 / (1 + np.exp(-base_logit))
    ex = shap.TreeExplainer(b["model"])
    sv = ex.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    ev = np.atleast_1d(ex.expected_value)
    base_logit = float(ev[-1]) if len(ev) > 1 else float(ev[0])
    return sv[0], 1 / (1 + np.exp(-base_logit))


def lime_for(b, x, n_samples=3000):
    rs = np.random.RandomState(0)
    bg = b["Xtr"][rs.choice(len(b["Xtr"]), min(3000, len(b["Xtr"])), replace=False)]
    male_idx = XCOLS.index("Male")
    ex = LimeTabularExplainer(
        bg, feature_names=XCOLS, class_names=["No disease", "Disease"], categorical_features=[male_idx],
        categorical_names={male_idx: ["Female", "Male"]}, mode="classification",
        discretize_continuous=True, random_state=0)
    e = ex.explain_instance(x, lambda A: proba(b, A), num_features=len(XCOLS), labels=(1,), num_samples=n_samples)
    w = np.zeros(len(XCOLS))
    for j, v in e.as_map()[1]:
        w[j] = v
    return w, float(e.score), e.as_list(label=1)


def top3(v):
    return set(np.argsort(-np.abs(v))[:3])


def bar_fig(values, title, xlabel):
    order = np.argsort(np.abs(values))
    names = [LABELS[XCOLS[i]] for i in order]
    vals = values[order]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.barh(names, vals, color=["#c0392b" if v > 0 else "#2e6da4" for v in vals])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


# ----------------------------- sidebar inputs -----------------------------
st.sidebar.header("Patient values")
st.sidebar.caption("Tick 'n/a' if a value is not available; the training median is used instead.")
med = art["lgbm"]["med"]
vals, unknown = {}, []
for k in NUM:
    lo, hi, step = RANGES[k]
    default = float(np.clip(round(float(med[k]), 2), lo, hi))
    c1, c2 = st.sidebar.columns([2, 1])
    miss = c2.checkbox("n/a", key=f"miss_{k}", value=False, help="Value not available: use the training median") if k != "Age" else False
    v = c1.number_input(LABELS[k], min_value=lo, max_value=hi, value=default, step=step, key=f"v_{k}",
                        disabled=bool(miss))
    vals[k] = float(med[k]) if miss else float(v)
    if miss:
        unknown.append(k)
sex = st.sidebar.radio("Sex", ["Male", "Female"], horizontal=True)
model_key = st.sidebar.selectbox("Model to explain", list(MODEL_NAMES), format_func=lambda k: MODEL_NAMES[k])

x = np.array([[vals[k] for k in NUM] + [1.0 if sex == "Male" else 0.0]])
tab_main, tab_about = st.tabs(["Prediction and explanations", "About and limitations"])

# ----------------------------- main tab -----------------------------
with tab_main:
    st.title("Liver disease risk: SHAP vs LIME")
    st.warning("Research prototype. Not a diagnostic tool and not for clinical decisions. "
               "Trained on a small hospital-referred cohort (about 71% disease prevalence); "
               "probabilities are not calibrated to the general population.")

    cols = st.columns(2)
    for col, key in zip(cols, ["lr", "lgbm"]):
        p = float(proba(art[key], x)[0, 1])
        col.metric(f"{MODEL_NAMES[key]}: estimated probability of liver disease", f"{p:.0%}")
    if unknown:
        st.caption("Median-imputed values: " + ", ".join(LABELS[k] for k in unknown))

    b = art[model_key]
    s, base_p = shap_for(b, x)
    with st.spinner("Computing LIME explanation..."):
        w, r2, rules = lime_for(b, x[0])

    # Optional blind labelling for the user study
    if STUDY_MODE:
        if "swap" not in st.session_state:
            st.session_state["swap"] = random.random() < 0.5
        swap = st.session_state["swap"]
    else:
        swap = False
    shap_label, lime_label = ("SHAP", "LIME") if not STUDY_MODE else (("Method B", "Method A") if swap else ("Method A", "Method B"))

    st.subheader(f"Explanations for the {MODEL_NAMES[model_key]} model")
    st.caption("Red bars push the estimate toward disease, blue bars away from it. SHAP and LIME use different scales: "
               "compare the order and direction of the bars, not their length. Bars start from the model's average output on "
               f"its training data (about {base_p:.0%}, computed on the log-odds scale), which is not the same number as the "
               "cohort's overall disease rate.")
    c1, c2 = st.columns(2)
    shap_fig = bar_fig(s, f"{shap_label}" if STUDY_MODE else "SHAP (log-odds contribution)", "contribution to log-odds")
    lime_fig = bar_fig(w, f"{lime_label}" if STUDY_MODE else "LIME (local probability weight)", "local weight")
    first, second = (c2, c1) if (STUDY_MODE and swap) else (c1, c2)
    first.pyplot(shap_fig)
    second.pyplot(lime_fig)

    # Plain-language summary from SHAP
    order = np.argsort(-np.abs(s))
    up = [f"{LABELS[XCOLS[i]]} = {x[0, i]:g}" for i in order if s[i] > 0][:3]
    down = [f"{LABELS[XCOLS[i]]} = {x[0, i]:g}" for i in order if s[i] < 0][:3]
    st.markdown("**Largest factors (from SHAP).** "
                f"Toward disease: {', '.join(up) if up else 'none'}. "
                f"Away from disease: {', '.join(down) if down else 'none'}.")

    # Agreement between the two methods
    t_s, t_w = top3(s), top3(w)
    jac = len(t_s & t_w) / len(t_s | t_w)
    rho = spearmanr(np.abs(s), np.abs(w)).correlation if np.ptp(np.abs(s)) > 0 and np.ptp(np.abs(w)) > 0 else float("nan")
    t3 = list(t_s)
    sign_top3 = float(np.mean(np.sign(s[t3]) == np.sign(w[t3])))
    both = (np.abs(s) > 1e-6) & (np.abs(w) > 1e-6)
    opp = [LABELS[XCOLS[i]] for i in range(len(XCOLS)) if both[i] and np.sign(s[i]) != np.sign(w[i])]
    sign_all = float(np.mean(np.sign(s[both]) == np.sign(w[both]))) if both.any() else float("nan")
    a, bcol, c, ee, d = st.columns(5)
    a.metric("Top-3 overlap", f"{jac:.2f}")
    bcol.metric("Rank correlation", "n/a" if np.isnan(rho) else f"{rho:.2f}")
    c.metric("Sign agreement (top 3)", f"{sign_top3:.0%}")
    ee.metric("Sign agreement (all features)", "n/a" if np.isnan(sign_all) else f"{sign_all:.0%}")
    d.metric("LIME local fit (R²)", f"{r2:.2f}")
    if opp:
        st.caption("Features where SHAP and LIME point in opposite directions: " + ", ".join(opp) + ".")
    if jac < 0.5 or (not np.isnan(sign_all) and sign_all < 0.8) or r2 < 0.2:
        st.warning("The two explanation methods only partly agree for this case, or LIME's local fit is weak. "
                   "Treat the explanations with caution. (Heuristic thresholds, not validated.)")
    with st.expander("LIME rules (discretised features)"):
        st.table(pd.DataFrame(rules, columns=["Rule", "Weight"]).round(4))

    # Optional study questionnaire
    if STUDY_MODE:
        st.divider()
        st.subheader("Study questionnaire")
        st.caption("Participation is voluntary and no personal data are collected. "
                   "Replace this text with your ethics-approved consent statement.")
        with st.form("study_form", clear_on_submit=True):
            pid = st.text_input("Participant ID (anonymous code)")
            role = st.selectbox("Your role", ["Clinician", "Medical student", "Patient / layperson", "Other"])
            trust = st.slider("I trust the model's explanation for this case (1 = not at all, 5 = completely)", 1, 5, 3)
            understand = st.slider("I understand why the model produced this estimate (1-5)", 1, 5, 3)
            useful = st.slider("This explanation would help me judge whether to rely on the estimate (1-5)", 1, 5, 3)
            easier = st.radio("Which explanation was easier to understand?", ["Method A", "Method B", "Both equally"],
                              horizontal=True)
            comment = st.text_area("Comments (optional)")
            if st.form_submit_button("Submit") and pid.strip():
                shap_is = "B" if swap else "A"
                row = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), participant=pid.strip(), role=role,
                           model=model_key, **{k: vals[k] for k in NUM}, sex=sex, unknown=";".join(unknown),
                           shap_is_method=shap_is, trust=trust, understand=understand, useful=useful,
                           easier=easier, top3_overlap=round(jac, 3), sign_agree_top3=round(sign_top3, 3),
                           sign_agree_all=("" if np.isnan(sign_all) else round(sign_all, 3)),
                           lime_r2=round(r2, 3), comment=comment)
                pd.DataFrame([row]).to_csv(RESPONSES, mode="a", header=not RESPONSES.exists(), index=False)
                st.session_state["swap"] = random.random() < 0.5
                st.success("Response saved. Change the values for the next case.")

# ----------------------------- about tab -----------------------------
with tab_about:
    st.header("About and limitations")
    oa = art.get("oof_auc", {})
    st.markdown(f"""
**Training data.** {art.get('trained_on', 'UCI Indian Liver Patient Dataset (ILPD), de-duplicated')}.
Models: Logistic Regression and a small regularised LightGBM, fixed hyperparameters.

**Expected performance (out-of-fold, grouped CV).** ROC-AUC about {oa.get('lr', float('nan')):.2f} (Logistic Regression)
and {oa.get('lgbm', float('nan')):.2f} (LightGBM). This is modest: the models are weak predictors.

**Why not the larger Kaggle dataset?** An audit found only ~758 distinct laboratory profiles among 30,691 Kaggle rows,
with age and gender reassigned across copies, and nearly every Kaggle row sharing a lab profile with an ILPD record.
Models trained on it look near-perfect under random splits but do not generalise.

**How to read the explanations.** SHAP values (log-odds) and LIME weights (probability) are on different scales; compare
ranks and signs, not magnitudes. Different models with similar accuracy can give different explanations, and LIME's
local fit can be weak. Agreement between methods is not proof that an explanation is clinically correct.

**Intended use.** Research and teaching on explainability only.
""")
