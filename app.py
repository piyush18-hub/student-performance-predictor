"""
AI Student Performance Predictor - Interactive Dashboard
Run:  streamlit run app.py
"""
from pathlib import Path
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="AI Student Performance Predictor", page_icon="🎓", layout="wide")
st.markdown("""<style>
.hero{padding:22px 28px;border-radius:18px;background:linear-gradient(120deg,#00D4FF22,#7B2FF722);
border:1px solid #00D4FF55;margin-bottom:14px}
.hero h1{margin:0;font-size:2.2rem}.hero p{margin:4px 0 0;color:#9FB3D9}
.badge{display:inline-block;padding:8px 22px;border-radius:30px;font-weight:700;font-size:1.2rem}
.pass{background:#00C853;color:#00260f}.fail{background:#FF5252;color:#2b0000}
.tip{padding:10px 14px;border-left:4px solid #00D4FF;background:#151C33;border-radius:8px;margin:6px 0}
</style>""", unsafe_allow_html=True)

def make_data(n=600):
    """Fallback: regenerate the dataset if the CSV is not found (e.g. on cloud deploy)."""
    rng = np.random.default_rng(42)
    study = np.clip(rng.normal(3.5, 1.5, n), 0.5, 8).round(1)
    attend = np.clip(rng.normal(80, 12, n), 40, 100).round(0)
    prev = np.clip(rng.normal(65, 14, n), 20, 100).round(0)
    sleep = np.clip(rng.normal(6.8, 1.2, n), 3, 10).round(1)
    assign = np.clip(rng.normal(75, 15, n), 20, 100).round(0)
    internet = rng.choice(["Yes", "No"], n, p=[0.8, 0.2])
    tuition = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    gender = rng.choice(["Male", "Female"], n)
    score = (6*study + 0.25*attend + 0.3*prev + 1.2*sleep + 0.15*assign
             + np.where(tuition == "Yes", 3, 0) + np.where(internet == "Yes", 2, 0)
             - 26 + rng.normal(0, 4, n))
    score = np.clip(score, 0, 100).round(1)
    d = pd.DataFrame({"Gender": gender, "StudyHoursPerDay": study, "AttendancePercent": attend,
        "PreviousScore": prev, "SleepHours": sleep, "AssignmentScore": assign,
        "InternetAccess": internet, "ExtraTuition": tuition, "FinalScore": score})
    d["Result"] = np.where(d.FinalScore >= 40, "Pass", "Fail")
    return d

@st.cache_data
def load():
    here = Path(__file__).resolve().parent
    for p in [here / "data" / "student_data.csv", here / "student_data.csv", Path("data/student_data.csv")]:
        if p.exists():
            return pd.read_csv(p)
    for p in here.rglob("student_data.csv"):
        return pd.read_csv(p)
    return make_data()

@st.cache_resource
def train(df):
    data = pd.get_dummies(df.drop(columns=["Result"]), drop_first=True)
    X, y = data.drop(columns=["FinalScore"]), data["FinalScore"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = LinearRegression().fit(Xtr, ytr)
    p = m.predict(Xte)
    return m, X.columns, r2_score(yte, p), mean_absolute_error(yte, p)

df = load(); model, cols, r2, mae = train(df)

def predict(study, attend, prev, sleep, assign, net, tuition, gender="Male"):
    row = pd.DataFrame(0.0, index=[0], columns=cols)
    row.loc[0, ["StudyHoursPerDay","AttendancePercent","PreviousScore","SleepHours","AssignmentScore"]] = [study, attend, prev, sleep, assign]
    if "InternetAccess_Yes" in row: row["InternetAccess_Yes"] = 1.0 if net == "Yes" else 0.0
    if "ExtraTuition_Yes" in row: row["ExtraTuition_Yes"] = 1.0 if tuition == "Yes" else 0.0
    if "Gender_Male" in row: row["Gender_Male"] = 1.0 if gender == "Male" else 0.0
    return float(np.clip(model.predict(row)[0], 0, 100))

st.markdown("""<div class="hero"><h1>🎓 AI Student Performance Predictor</h1>
<p>Move the sliders - the AI predicts the final score in real time and suggests how to improve.</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🧑‍🎓 Student Profile")
    name = st.text_input("Student name", "Rahul")
    study = st.slider("Study hours / day", 0.5, 8.0, 3.5, 0.5)
    attend = st.slider("Attendance %", 40, 100, 80)
    prev = st.slider("Previous exam score", 20, 100, 65)
    sleep = st.slider("Sleep hours", 3.0, 10.0, 7.0, 0.5)
    assign = st.slider("Assignment score", 20, 100, 75)
    net = st.radio("Internet access", ["Yes", "No"], horizontal=True)
    tuition = st.radio("Extra tuition", ["Yes", "No"], horizontal=True)
    st.caption(f"Model: Linear Regression | R² = {r2:.2f} | MAE = {mae:.1f} marks")

score = predict(study, attend, prev, sleep, assign, net, tuition)
passed = score >= 40
grade = "A+" if score >= 85 else "A" if score >= 75 else "B" if score >= 60 else "C" if score >= 50 else "D" if score >= 40 else "F"

tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "🧪 What-If Simulator", "📊 Data Insights"])

with tab1:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=score,
            delta={"reference": float(df.FinalScore.mean()), "suffix": " vs class avg"},
            title={"text": f"Predicted Final Score - {name}"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#00D4FF"},
                   "steps": [{"range": [0, 40], "color": "#5b1a1a"}, {"range": [40, 60], "color": "#5b4a1a"},
                             {"range": [60, 100], "color": "#1a5b3a"}],
                   "threshold": {"line": {"color": "white", "width": 4}, "value": 40}}))
        fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", font_color="#EAF0FF", margin=dict(t=70, b=10))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f'<span class="badge {"pass" if passed else "fail"}">{"✅ PASS" if passed else "⚠️ AT RISK"} &nbsp;|&nbsp; Grade {grade}</span>', unsafe_allow_html=True)
    with c2:
        cats = ["Study", "Attendance", "Prev Score", "Sleep", "Assignments"]
        you = [study/8*100, attend, prev, sleep/10*100, assign]
        avg = [df.StudyHoursPerDay.mean()/8*100, df.AttendancePercent.mean(), df.PreviousScore.mean(),
               df.SleepHours.mean()/10*100, df.AssignmentScore.mean()]
        r = go.Figure()
        r.add_trace(go.Scatterpolar(r=you+you[:1], theta=cats+cats[:1], fill="toself", name=name, line_color="#00D4FF"))
        r.add_trace(go.Scatterpolar(r=avg+avg[:1], theta=cats+cats[:1], fill="toself", name="Class average", line_color="#FF9F1C", opacity=.5))
        r.update_layout(height=360, polar=dict(radialaxis=dict(range=[0, 100])), paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#EAF0FF", title="Profile vs Class Average", margin=dict(t=60, b=10))
        st.plotly_chart(r, width="stretch")

    st.subheader("💡 AI Recommendations")
    tips = []
    if study < 3: tips.append(f"📚 Study more: +1 hour/day adds about **{predict(study+1,attend,prev,sleep,assign,net,tuition)-score:.1f} marks**.")
    if attend < 80: tips.append(f"🏫 Improve attendance: +10% adds about **{predict(study,min(attend+10,100),prev,sleep,assign,net,tuition)-score:.1f} marks**.")
    if sleep < 6.5: tips.append("😴 Sleep 7+ hours - rest improves focus and scores.")
    if assign < 70: tips.append("📝 Submit assignments on time - they directly lift the final score.")
    if net == "No": tips.append("🌐 Get internet access for online learning resources.")
    if not tips: tips.append("🌟 Excellent habits! Keep the routine going.")
    for t in tips: st.markdown(f'<div class="tip">{t}</div>', unsafe_allow_html=True)

with tab2:
    st.subheader("What happens if the student changes one habit?")
    var = st.selectbox("Change this factor", ["Study hours / day", "Attendance %", "Previous score", "Sleep hours", "Assignment score"])
    rng = {"Study hours / day": np.arange(0.5, 8.1, 0.5), "Attendance %": np.arange(40, 101, 5),
           "Previous score": np.arange(20, 101, 5), "Sleep hours": np.arange(3, 10.1, 0.5), "Assignment score": np.arange(20, 101, 5)}[var]
    def with_var(v):
        a = [study, attend, prev, sleep, assign]; a[["Study hours / day","Attendance %","Previous score","Sleep hours","Assignment score"].index(var)] = v
        return predict(*a, net, tuition)
    ys = [with_var(v) for v in rng]
    f = go.Figure(go.Scatter(x=rng, y=ys, mode="lines+markers", line=dict(color="#00D4FF", width=4), fill="tozeroy", fillcolor="rgba(0,212,255,.12)"))
    f.add_hline(y=40, line_dash="dash", line_color="#FF5252", annotation_text="Pass mark")
    f.update_layout(height=400, xaxis_title=var, yaxis_title="Predicted score", yaxis_range=[0, 100],
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#EAF0FF")
    st.plotly_chart(f, width="stretch")

with tab3:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students", len(df)); k2.metric("Average score", f"{df.FinalScore.mean():.1f}")
    k3.metric("Pass rate", f"{(df.Result=='Pass').mean()*100:.0f}%"); k4.metric("Model accuracy (R²)", f"{r2:.2f}")
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(df, x="StudyHoursPerDay", y="FinalScore", color="Result", title="Study Hours vs Score",
                              color_discrete_map={"Pass": "#00C853", "Fail": "#FF5252"}, template="plotly_dark"), width="stretch")
    corr = df.select_dtypes("number").corr()
    b.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Correlation Heatmap", template="plotly_dark"), width="stretch")
    with st.expander("🔍 View dataset"): st.dataframe(df, width="stretch")
