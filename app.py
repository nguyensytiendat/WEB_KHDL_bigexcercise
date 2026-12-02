from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


ROOT = Path(__file__).resolve().parents[1]
BRAND_LOGO = Path(__file__).resolve().parent / "assets" / "bk-logo.svg"
DEFAULT_CSV = ROOT / "zheng_hinh5c.csv"
FEATURES = ["last_mm", "change_1m", "mean_change_3m", "month_sin", "month_cos"]
SEED = 42
AUTO = "Tự động chọn (3 mô hình notebook)"
ALGORITHMS = [AUTO, "Random Forest", "Gradient Boosting", "SVR", "CatBoost"]

st.set_page_config(page_title="Dự báo sụt lún | Zhouzi", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink: #12363b; --muted: #58777a; --teal: #087f82; --blue: #2874a6; }
    .stApp { background: linear-gradient(135deg, #f5fbfa 0%, #ffffff 52%, #edf6fb 100%); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: 0 !important; }
    [data-testid="stMetric"] { background: #ffffff; border: 1px solid #d8e9e7; border-radius: 6px; padding: 14px 16px; }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { font-size: 1.35rem; }
    div[data-baseweb="select"] > div { border-color: #b7d7d4; }
    .eyebrow { color: var(--teal); font-size: .82rem; font-weight: 700; text-transform: uppercase; }
    .subtle { color: var(--muted); }
    .sidebar-brand { margin: .25rem 0 1.2rem; padding-bottom: 1rem; border-bottom: 1px solid #d8e9e7; }
    .sidebar-brand img { display: block; width: 118px; height: auto; margin: 0 0 .6rem; }
    .sidebar-brand p { color: var(--ink); font-size: .88rem; font-weight: 600; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_monthly(source: str | Path | object) -> pd.DataFrame:
    data = pd.read_csv(source, usecols=["site", "date", "displacement_mm"], dtype={"site": "string"})
    data["site"] = data["site"].str.strip()
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="raise")
    data["displacement_mm"] = pd.to_numeric(data["displacement_mm"], errors="raise")
    if data.empty or data.isna().any().any() or not np.isfinite(data["displacement_mm"]).all():
        raise ValueError("CSV rỗng hoặc có giá trị thiếu/vô hạn trong các cột bắt buộc.")
    data["month"] = data["date"].dt.to_period("M")
    if data["site"].eq("").any() or data.duplicated(["site", "month"]).any():
        raise ValueError("Mỗi mã điểm chỉ được có một giá trị trong một tháng.")
    return data.sort_values(["site", "month"])


def build_samples(data: pd.DataFrame) -> pd.DataFrame:
    groups = []
    for site, part in data.groupby("site", sort=True):
        level = part.set_index("month")["displacement_mm"]
        calendar = pd.period_range(level.index.min(), level.index.max(), freq="M")
        level = level.reindex(calendar)
        target_month = calendar + 1
        phase = 2 * np.pi * (target_month.month - 1) / 12
        frame = pd.DataFrame({
            "site": site,
            "origin": calendar,
            "target_month": target_month,
            "last_mm": level.to_numpy(),
            "change_1m": level.diff().to_numpy(),
            "mean_change_3m": level.diff(3).to_numpy() / 3,
            "month_sin": np.sin(phase),
            "month_cos": np.cos(phase),
            "actual_mm": level.shift(-1).to_numpy(),
        })
        frame["delta_mm"] = frame["actual_mm"] - frame["last_mm"]
        groups.append(frame)
    return (pd.concat(groups, ignore_index=True).dropna(subset=FEATURES)
            .sort_values(["target_month", "site"]).reset_index(drop=True))


def split_by_month(labeled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = pd.Index(labeled["target_month"].unique()).sort_values()
    if len(months) < 12:
        raise ValueError("Cần ít nhất 12 tháng có mẫu hợp lệ để đánh giá theo thời gian.")
    test_size = int(np.ceil(len(months) * 0.2))
    cutoff = months[-test_size]
    train = labeled.loc[labeled["target_month"] < cutoff].reset_index(drop=True)
    test = labeled.loc[labeled["target_month"] >= cutoff].copy()
    return train, test


def model_options() -> dict[str, tuple[object, dict[str, list]]]:
    options = {
        "Random Forest": (
            RandomForestRegressor(n_estimators=120, random_state=SEED, n_jobs=1),
            {"max_depth": [3, None], "min_samples_leaf": [2, 5]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=SEED, n_estimators=80),
            {"max_depth": [1, 2], "learning_rate": [0.03, 0.1]},
        ),
        "SVR": (
            make_pipeline(StandardScaler(), SVR()),
            {"svr__C": [0.5, 5, 25], "svr__epsilon": [0.1, 0.5]},
        ),
    }
    if CatBoostRegressor is not None:
        options["CatBoost"] = (
            CatBoostRegressor(
                loss_function="MAE", random_seed=SEED, verbose=False,
                thread_count=1, allow_writing_files=False,
            ),
            {"depth": [4, 6], "learning_rate": [0.03, 0.1], "iterations": [200]},
        )
    return options


def time_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    months = pd.Index(train["target_month"].unique()).sort_values()
    folds = []
    for earlier, later in TimeSeriesSplit(n_splits=3).split(months):
        fit_rows = np.flatnonzero(train["target_month"].isin(months[earlier]))
        val_rows = np.flatnonzero(train["target_month"].isin(months[later]))
        folds.append((fit_rows, val_rows))
    return folds


def fit_selected(train: pd.DataFrame, selected: str):
    options = model_options()
    folds = time_folds(train)
    names = [name for name in options if name != "CatBoost"] if selected == AUTO else [selected]
    if selected not in (AUTO, *options):
        raise ValueError(f"Thuật toán {selected} chưa khả dụng trong môi trường này.")
    finalists = []
    for name in names:
        estimator, params = options[name]
        search = GridSearchCV(
            estimator, params, scoring="neg_mean_absolute_error", cv=folds,
            refit=True, error_score="raise", n_jobs=1,
        )
        search.fit(train[FEATURES], train["delta_mm"])
        finalists.append((name, search.best_estimator_, -search.best_score_, search.best_params_))
    return min(finalists, key=lambda item: item[2])


def error_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    return {
        "MAE (mm)": mean_absolute_error(actual, predicted),
        "RMSE (mm)": np.sqrt(mean_squared_error(actual, predicted)),
        "R²": r2_score(actual, predicted) if actual.nunique() > 1 else np.nan,
    }


def run_forecast(data: pd.DataFrame, selected: str):
    samples = build_samples(data)
    labeled = samples.dropna(subset=["actual_mm"])
    train, test = split_by_month(labeled)
    model_name, model, cv_mae, best_params = fit_selected(train, selected)

    test["prediction_mm"] = test["last_mm"] + model.predict(test[FEATURES])
    test["baseline_mm"] = test["last_mm"]
    test["trend_mm"] = test["last_mm"] + test["change_1m"]
    scores = []
    for label, column in [
        (model_name, "prediction_mm"),
        ("Giữ mức kỳ trước", "baseline_mm"),
        ("Lặp lại thay đổi kỳ trước", "trend_mm"),
    ]:
        scores.append({"Mô hình": label, **error_metrics(test["actual_mm"], test[column])})

    future = samples.loc[samples["origin"] == data["month"].max()].copy()
    if future.empty:
        raise ValueError("Không có điểm nào đủ dữ liệu lịch sử để tạo dự báo kỳ kế tiếp.")
    final_model = clone(model).fit(labeled[FEATURES], labeled["delta_mm"])
    future["forecast_mm"] = future["last_mm"] + final_model.predict(future[FEATURES])
    future["trend_mm"] = future["last_mm"] + future["change_1m"]
    return model_name, cv_mae, best_params, train, test, future, pd.DataFrame(scores)


st.markdown('<p class="eyebrow">GE1027 · Zhouzi · InSAR</p>', unsafe_allow_html=True)
st.title("Dự báo chuyển vị mặt đất")
st.markdown(
    '<p class="subtle">Dự báo trước một tháng từ chuỗi quan trắc theo điểm. '
    'Số âm biểu thị chuyển dịch xuống, đơn vị mm.</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    logo_data = base64.b64encode(BRAND_LOGO.read_bytes()).decode("ascii")
    st.markdown(
        f'<div class="sidebar-brand"><img src="data:image/svg+xml;base64,{logo_data}" '
        'alt="Logo Bách Khoa TP.HCM"><p>by Nguyễn Sỹ Tiến Đạt</p></div>',
        unsafe_allow_html=True,
    )
    st.header("Thiết lập")
    uploaded = st.file_uploader("Dữ liệu CSV", type=["csv"])
    selected = st.selectbox("Thuật toán", ALGORITHMS, index=0)
    st.caption("Tự động chọn so sánh 3 mô hình trong notebook. Chọn CatBoost để huấn luyện riêng thuật toán đó.")
    if CatBoostRegressor is None:
        st.warning("CatBoost chưa được cài. Cài các gói trong webapp/requirements.txt để bật thuật toán này.")

if uploaded is not None:
    source = uploaded
    source_label = uploaded.name
elif DEFAULT_CSV.exists():
    source = DEFAULT_CSV
    source_label = DEFAULT_CSV.name
else:
    source = None
    source_label = ""

if source is None:
    st.info("Tải lên CSV có các cột site, date, displacement_mm để bắt đầu.")
    st.stop()

try:
    data = read_monthly(source)
    with st.spinner("Đang tạo đặc trưng, kiểm định theo thời gian và huấn luyện mô hình..."):
        model_name, cv_mae, best_params, train, test, future, scores = run_forecast(data, selected)
except Exception as error:
    st.error(f"Không thể tạo dự báo: {error}")
    st.stop()

st.caption(f"Nguồn: {source_label} · {len(data):,} quan sát · {data['site'].nunique()} điểm · "
           f"{data['month'].min()} đến {data['month'].max()}")

future_month = future["target_month"].iloc[0]
metric_cols = st.columns(4)
metric_cols[0].metric("Thuật toán", model_name)
metric_cols[1].metric("MAE CV (mm)", f"{cv_mae:.3f}")
metric_cols[2].metric("Tháng dự báo", str(future_month))
metric_cols[3].metric("Điểm dự báo", len(future))

forecast_tab, evaluation_tab, method_tab = st.tabs(["Dự báo kỳ tới", "Đánh giá", "Phương pháp"])

with forecast_tab:
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Dự báo từng điểm")
        st.caption("Giá trị chuyển vị (mm)")
        display_future = future[["site", "last_mm", "forecast_mm", "trend_mm"]].copy()
        display_future.columns = ["Điểm", "Gần nhất", "Dự báo ML", "Ngoại suy"]
        st.dataframe(
            display_future.style.format({
            "Gần nhất": "{:.2f}",
            "Dự báo ML": "{:.2f}",
            "Ngoại suy": "{:.2f}",
            }),
            width="stretch", hide_index=True,
        )
        st.download_button(
            "Tải kết quả CSV",
            future[["site", "origin", "target_month", "last_mm", "forecast_mm", "trend_mm"]]
            .to_csv(index=False).encode("utf-8-sig"),
            file_name="du_bao_ky_tiep.csv", mime="text/csv",
        )
    with right:
        future_plot = future.melt(
            id_vars="site", value_vars=["forecast_mm", "trend_mm"],
            var_name="Phương pháp", value_name="Chuyển vị (mm)",
        )
        future_plot["Phương pháp"] = future_plot["Phương pháp"].map({
            "forecast_mm": "Mô hình ML", "trend_mm": "Ngoại suy xu hướng",
        })
        chart = px.bar(
            future_plot,
            x="site", y="Chuyển vị (mm)", color="Phương pháp", barmode="group",
            color_discrete_map={"Mô hình ML": "#087f82", "Ngoại suy xu hướng": "#70a6c8"},
        )
        chart.update_layout(legend_title_text="", margin=dict(l=8, r=8, t=16, b=8),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        chart.update_xaxes(title="Mã điểm", showgrid=False)
        chart.update_yaxes(title="Chuyển vị (mm)", gridcolor="#e2eeed")
        st.plotly_chart(chart, width="stretch")
    st.info("Đây là dự báo ngoài kỳ dữ liệu. Với dữ liệu mẫu, tháng 01/2022 không có số đo thực tế để đối chiếu.")

with evaluation_tab:
    st.subheader("Kiểm tra trên các tháng cuối")
    st.caption(f"Tập học: {len(train)} mẫu · Tập kiểm tra: {len(test)} mẫu · "
               f"{test['target_month'].min()} đến {test['target_month'].max()}")
    st.dataframe(scores.style.format({"MAE (mm)": "{:.3f}", "RMSE (mm)": "{:.3f}", "R²": "{:.3f}"}),
                 width="stretch", hide_index=True)
    actual_plot = test[["target_month", "site", "actual_mm", "prediction_mm"]].melt(
        id_vars=["target_month", "site"], var_name="Loại", value_name="Chuyển vị (mm)"
    )
    actual_plot["target_month"] = actual_plot["target_month"].astype(str)
    actual_plot["Loại"] = actual_plot["Loại"].map({
        "actual_mm": "Số hóa từ hình", "prediction_mm": "Dự báo ML",
    })
    chart = px.line(actual_plot, x="target_month", y="Chuyển vị (mm)", color="Loại",
                    facet_col="site", facet_col_wrap=3, markers=True,
                    color_discrete_map={"Số hóa từ hình": "#2874a6", "Dự báo ML": "#087f82"})
    chart.update_layout(legend_title_text="", margin=dict(l=8, r=8, t=28, b=8),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    chart.update_xaxes(title="Tháng", showgrid=False)
    chart.update_yaxes(title="Chuyển vị (mm)", gridcolor="#e2eeed")
    st.plotly_chart(chart, width="stretch")

with method_tab:
    st.subheader("Cấu hình được huấn luyện")
    st.write(f"**Thuật toán:** {model_name}")
    st.write(f"**Tham số tốt nhất trong kiểm định thời gian:** `{best_params}`")
    st.markdown(
        "- Đặc trưng gồm mức tháng gần nhất, thay đổi 1 tháng, trung bình thay đổi 3 tháng và mùa vụ sin/cos.\n"
        "- Các khoảng trống tháng được giữ là thiếu; không nội suy và không nối hai tháng không liền kề.\n"
        "- Tập kiểm tra là 20% tháng cuối. Sau đánh giá, cấu hình được chọn được huấn luyện lại trên toàn bộ mẫu có nhãn.\n"
        "- MAE/RMSE/R² là độ phù hợp với chuỗi số hóa từ hình, không phải xác nhận độ chính xác thực địa."
    )