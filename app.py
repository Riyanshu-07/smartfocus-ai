from flask import Flask, render_template, request, session, redirect, url_for
import pickle
import sqlite3
import shap
import os

# ── Matplotlib (no JS charts) ──────────────────────────────
import matplotlib
matplotlib.use('Agg')                  # non-GUI backend, required for Flask
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io, base64

app = Flask(__name__)
app.secret_key = "secret123"

# ---------------- LOAD MODEL ----------------
model    = pickle.load(open("model/model.pkl", "rb"))
scaler   = pickle.load(open("model/scaler.pkl", "rb"))
explainer = shap.TreeExplainer(model)

FEATURE_NAMES = ["Study Hours", "Break Time", "Noise", "Lighting", "Distractions"]
COLORS        = ["#0d6efd", "#198754", "#ffc107", "#6f42c1", "#dc3545"]

# ---------------- CHART GENERATOR ----------------
def make_charts(importance, shap_data, trend):
    """
    Generates a single PNG with 3 subplots:
      1. Feature Importance  (horizontal bar)
      2. SHAP Values         (positive/negative horizontal bar)
      3. Score Trend         (line chart of last 10 predictions)
    Returns a base64 string to embed directly in <img src="...">.
    """
    fig = plt.figure(figsize=(12, 9), facecolor="#f8fafc")
    gs  = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.4)

    ax1 = fig.add_subplot(gs[0, 0])   # Feature Importance
    ax2 = fig.add_subplot(gs[0, 1])   # SHAP Values
    ax3 = fig.add_subplot(gs[1, :])   # Trend line (full width)

    # ── 1. Feature Importance ──────────────────────────────
    bars = ax1.barh(FEATURE_NAMES, importance, color=COLORS,
                    edgecolor="white", height=0.6)
    ax1.set_title("Feature Importance", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Importance Score", fontsize=9)
    ax1.invert_yaxis()
    ax1.set_facecolor("#f8fafc")
    ax1.tick_params(labelsize=9)
    ax1.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, importance):
        ax1.text(bar.get_width() + 0.002,
                 bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=8, color="#444")

    # ── 2. SHAP Values ─────────────────────────────────────
    shap_colors = ["#0d6efd" if v >= 0 else "#dc3545" for v in shap_data]
    sbars = ax2.barh(FEATURE_NAMES, shap_data, color=shap_colors,
                     edgecolor="white", height=0.6)
    ax2.axvline(0, color="#333", linewidth=0.8, linestyle="--")
    ax2.set_title("SHAP Impact on Prediction", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Impact  (+ helps  /  − hurts)", fontsize=9)
    ax2.invert_yaxis()
    ax2.set_facecolor("#f8fafc")
    ax2.tick_params(labelsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(sbars, shap_data):
        offset = 0.05 if val >= 0 else -0.05
        ax2.text(val + offset,
                 bar.get_y() + bar.get_height() / 2,
                 f"{val:+.2f}", va="center", fontsize=8,
                 color="#0d6efd" if val >= 0 else "#dc3545")
    pos_patch = mpatches.Patch(color="#0d6efd", label="Positive impact")
    neg_patch = mpatches.Patch(color="#dc3545", label="Negative impact")
    ax2.legend(handles=[pos_patch, neg_patch], fontsize=8, loc="lower right")

    # ── 3. Score Trend ─────────────────────────────────────
    if len(trend) > 1:
        x = range(1, len(trend) + 1)
        ax3.plot(x, trend, marker="o", color="#0d6efd", linewidth=2,
                 markersize=6, markerfacecolor="white", markeredgewidth=2)
        ax3.fill_between(x, trend, alpha=0.08, color="#0d6efd")
        for xi, yi in zip(x, trend):
            ax3.annotate(f"{yi:.1f}", (xi, yi),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8, color="#555")
        ax3.set_xticks(list(x))
        ax3.set_xticklabels([f"#{i}" for i in x], fontsize=9)
        ax3.set_ylim(max(0, min(trend) - 10), min(100, max(trend) + 15))
    else:
        ax3.text(0.5, 0.5, "Run more predictions to see your trend",
                 ha="center", va="center", transform=ax3.transAxes,
                 fontsize=11, color="#888")

    ax3.set_title("Score Trend (last 10 predictions)", fontsize=12,
                  fontweight="bold", pad=10)
    ax3.set_ylabel("Productivity Score", fontsize=9)
    ax3.set_xlabel("Prediction #", fontsize=9)
    ax3.set_facecolor("#f8fafc")
    ax3.set_ylim(bottom=0)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.tick_params(labelsize=9)
    ax3.yaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Convert to base64 ───────────────────────────────────
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_b64

# ---------------- INIT DB ----------------
def init_db():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            study REAL,
            break_time REAL,
            noise REAL,
            light REAL,
            distractions REAL,
            prediction REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form.get("username") == "admin" and request.form.get("password") == "1234":
            session["user"] = "admin"
            return redirect(url_for("home"))
    return render_template("login.html")

# ---------------- HOME ----------------
@app.route("/")
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect("history.db")
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM history")
    total = c.fetchone()[0]

    c.execute("SELECT prediction FROM history ORDER BY id DESC LIMIT 1")
    last = c.fetchone()
    last_score = round(last[0], 2) if last else "--"

    c.execute("SELECT AVG(prediction) FROM history")
    avg = c.fetchone()[0]
    avg_score = round(avg, 2) if avg else 0

    c.execute("SELECT prediction FROM history ORDER BY id ASC LIMIT 10")
    trend = [row[0] for row in c.fetchall()]

    conn.close()

    return render_template(
        "index.html",
        total=total,
        last_score=last_score,
        avg_score=avg_score,
        trend=trend
    )

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    try:
        data = [
            float(request.form["study_hours"]),
            float(request.form["break_time"]),
            float(request.form["noise_level"]),
            float(request.form["lighting_quality"]),
            float(request.form["distractions"])
        ]

        scaled = scaler.transform([data])
        result = model.predict(scaled)[0]

        # SAVE
        conn = sqlite3.connect("history.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO history (study, break_time, noise, light, distractions, prediction) VALUES (?,?,?,?,?,?)",
            (*data, result)
        )
        conn.commit()
        conn.close()

        # DASHBOARD STATS
        conn = sqlite3.connect("history.db")
        c = conn.cursor()

        c.execute("SELECT COUNT(*) FROM history")
        total = c.fetchone()[0]

        c.execute("SELECT AVG(prediction) FROM history")
        avg = c.fetchone()[0]
        avg_score = round(avg, 2) if avg else 0

        c.execute("SELECT prediction FROM history ORDER BY id ASC LIMIT 10")
        trend = [row[0] for row in c.fetchall()]

        last_score = round(result, 2)
        conn.close()

        # IMPORTANCE
        importance = model.feature_importances_.tolist()

        # SHAP
        shap_values = explainer.shap_values(scaled)
        shap_data   = shap_values[0].tolist()

        # ── Generate Matplotlib chart (replaces Chart.js) ──
        chart_img = make_charts(importance, shap_data, trend)

        # CATEGORY
        if result > 75:
            category = "High Productivity 🚀"
        elif result > 50:
            category = "Moderate Productivity 👍"
        else:
            category = "Low Productivity ⚠️"

        # INSIGHTS
        names    = FEATURE_NAMES
        insights = []
        for i, val in enumerate(shap_data):
            if val > 1:
                insights.append(f"🔥 {names[i]} is strongly boosting your productivity")
            elif val > 0:
                insights.append(f"👍 {names[i]} is helping your productivity slightly")
            else:
                insights.append(f"⚠️ {names[i]} is negatively affecting your productivity")

        # RECOMMENDATIONS
        study, brk, noise, light, dist = data
        recommendations = []

        if study < 4:
            recommendations.append("📚 Increase study time to 5–6 hours")
        elif study > 9:
            recommendations.append("⚖️ Too much studying → take balanced breaks")

        if brk > 3:
            recommendations.append("⏰ Reduce long breaks")
        elif brk < 1:
            recommendations.append("🧘 Take short breaks")

        if noise > 6:
            recommendations.append("🔇 Reduce noise for better focus")
        elif noise < 3:
            recommendations.append("🎧 Great noise-free environment")

        if light < 5:
            recommendations.append("💡 Improve lighting")
        elif light > 8:
            recommendations.append("🌟 Lighting is excellent")

        if dist > 5:
            recommendations.append("📵 Reduce distractions")
        elif dist == 0:
            recommendations.append("🚀 Perfect focus (no distractions)")

        if not recommendations:
            recommendations.append("✅ Your setup is already optimized")

        return render_template(
            "index.html",
            prediction=round(result, 2),
            importance=importance,       # kept for any future use
            shap_values=shap_data,       # kept for any future use
            chart_img=chart_img,         # ← NEW: base64 PNG for <img> tag
            input_vals=data,             # ← NEW: restore slider positions
            insights=insights,
            recommendations=recommendations,
            total=total,
            last_score=last_score,
            avg_score=avg_score,
            trend=trend,
            category=category
        )

    except Exception as e:
        return f"Error: {str(e)}"

# ---------------- HISTORY ----------------
@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()

    return render_template("history.html", rows=rows)

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001, debug=True)