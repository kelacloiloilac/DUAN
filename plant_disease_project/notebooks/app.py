from __future__ import annotations

import hashlib
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import streamlit as st
from PIL import Image

from app_utils import (
    EXPERIMENT_SPECS,
    FIG_DIR,
    explain_image,
    find_segmented_root,
    format_class_name,
    get_available_experiments,
    get_device,
    load_class_mapping,
    load_experiment_tables,
    load_test_split,
    load_trained_model,
    predict_pil_images,
    resolve_segmented_path,
    scan_batch_predictions,
)

st.set_page_config(
    page_title="PlantVillage XAI - Kiểm chứng Thành công & Thất bại",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .status-badge-ok {
        background: #dcfce7; color: #166534; padding: 0.45rem 0.8rem;
        border-radius: 0.5rem; font-weight: 600; border: 1px solid #86efac;
    }
    .status-badge-fail {
        background: #fee2e2; color: #991b1b; padding: 0.45rem 0.8rem;
        border-radius: 0.5rem; font-weight: 600; border: 1px solid #fca5a5;
    }
    .status-badge-warn {
        background: #fef3c7; color: #92400e; padding: 0.45rem 0.8rem;
        border-radius: 0.5rem; font-weight: 600; border: 1px solid #fcd34d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_resources():
    device = get_device()
    class_to_idx, idx_to_class = load_class_mapping()
    df_test = load_test_split()
    tables = load_experiment_tables()
    available_exps = get_available_experiments()
    seg_root = find_segmented_root(df_test.iloc[0]["file_path"] if len(df_test) > 0 else None)
    return {
        "device": device,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "num_classes": len(class_to_idx),
        "df_test": df_test,
        "tables": tables,
        "available_exps": available_exps,
        "seg_root": seg_root,
    }


@st.cache_resource
def get_cached_model(exp_id: str, num_classes: int):
    device = get_device()
    return load_trained_model(exp_id, num_classes=num_classes, device=device)


@st.cache_data(show_spinner=False)
def find_e8_comparison_samples(exp_id: str, num_classes: int, sample_n: int, seed: int) -> pd.DataFrame:
    """Quét nhanh một tập con Test có ảnh segmented tương ứng để tìm ca Color Đúng -> Segmented Sai / Đúng."""
    res = get_cached_resources()
    df_test = res["df_test"]
    seg_root = res["seg_root"]
    if seg_root is None or len(df_test) == 0:
        return pd.DataFrame()

    sub = df_test.sample(n=min(sample_n, len(df_test)), random_state=seed).reset_index(drop=True)
    matched_rows = []
    for _, row in sub.iterrows():
        seg_fp = resolve_segmented_path(row["file_path"], seg_root)
        if seg_fp is not None:
            matched_rows.append({
                "color_path": row["file_path"],
                "segmented_path": seg_fp,
                "class_idx": int(row["class_idx"]),
                "class_name": row["class_name"],
            })
    if not matched_rows:
        return pd.DataFrame()

    df_pair = pd.DataFrame(matched_rows)
    model, _ = get_cached_model(exp_id, num_classes)
    device = res["device"]

    c_preds, c_confs = scan_batch_predictions(model, df_pair["color_path"].tolist(), device)
    s_preds, s_confs = scan_batch_predictions(model, df_pair["segmented_path"].tolist(), device)

    df_pair["color_pred"] = c_preds
    df_pair["color_conf"] = np.round(c_confs * 100.0, 2)
    df_pair["seg_pred"] = s_preds
    df_pair["seg_conf"] = np.round(s_confs * 100.0, 2)
    df_pair["color_ok"] = df_pair["color_pred"] == df_pair["class_idx"]
    df_pair["seg_ok"] = df_pair["seg_pred"] == df_pair["class_idx"]
    return df_pair


@st.cache_data(show_spinner=False)
def find_class_errors(exp_id: str, num_classes: int, true_class_name: str, limit: int = 250) -> pd.DataFrame:
    """Quét tập Test của 1 lớp bệnh cụ thể để tìm các ca mô hình dự đoán sai hoặc tự tin thấp nhất."""
    res = get_cached_resources()
    df_cls = res["df_test"][res["df_test"]["class_name"] == true_class_name].head(limit).reset_index(drop=True)
    if len(df_cls) == 0:
        return pd.DataFrame()

    model, _ = get_cached_model(exp_id, num_classes)
    preds, confs = scan_batch_predictions(model, df_cls["file_path"].tolist(), res["device"])
    idx_to_class = res["idx_to_class"]

    out = df_cls[["file_path", "class_idx", "class_name"]].copy()
    out["pred_idx"] = preds
    out["pred_name"] = [idx_to_class[int(i)] for i in preds]
    out["pred_conf"] = np.round(confs * 100.0, 2)
    out["is_correct"] = out["pred_idx"] == out["class_idx"]
    return out.sort_values(by=["is_correct", "pred_conf"], ascending=[True, True]).reset_index(drop=True)


def plot_top5_bars(top5: List[dict], true_class_idx: Optional[int] = None):
    labels = [item["display_name"] for item in top5][::-1]
    probs = [item["prob"] * 100.0 for item in top5][::-1]
    colors = []
    for item in top5[::-1]:
        if true_class_idx is not None and item["class_idx"] == true_class_idx:
            colors.append("#16a34a")
        elif item is top5[0]:
            colors.append("#2563eb" if true_class_idx is None else "#dc2626")
        else:
            colors.append("#94a3b8")

    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    bars = ax.barh(labels, probs, color=colors, height=0.58)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Xác suất (%)")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, probs):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    plt.tight_layout()
    return fig


def get_master_row_metrics(tables: Dict[str, pd.DataFrame], exp_id: str) -> Optional[pd.Series]:
    master = tables.get("master")
    if master is None or len(master) == 0:
        return None
    matches = master[master["Experiment"].astype(str).str.startswith(exp_id)]
    return matches.iloc[0] if len(matches) > 0 else None


def parse_batch_labels(uploaded_csv, class_to_idx: Dict[str, int]) -> Dict[str, str]:
    labels = pd.read_csv(BytesIO(uploaded_csv.getvalue()), encoding="utf-8-sig", dtype=str).fillna("")
    required = {"filename", "class_name"}
    if not required.issubset(labels.columns):
        raise ValueError("CSV nhãn cần có đúng hai cột bắt buộc: filename, class_name.")

    labels["filename"] = labels["filename"].str.strip().map(lambda name: Path(name).name)
    labels["class_name"] = labels["class_name"].str.strip()
    labels = labels[(labels["filename"] != "") & (labels["class_name"] != "")]
    if labels["filename"].duplicated().any():
        raise ValueError("CSV nhãn có filename bị lặp; mỗi ảnh chỉ được khai báo một lần.")

    unknown = sorted(set(labels["class_name"]) - set(class_to_idx))
    if unknown:
        preview = ", ".join(unknown[:5])
        raise ValueError(f"Có tên lớp không có trong mapping: {preview}")
    return dict(zip(labels["filename"], labels["class_name"]))


resources = get_cached_resources()
available_exps = resources["available_exps"]
if not available_exps:
    st.error("Không tìm thấy checkpoint nào trong notebooks/results_plantvillage/checkpoints/. Vui lòng chạy notebook 02 trước.")
    st.stop()

idx_to_class = resources["idx_to_class"]
class_to_idx = resources["class_to_idx"]
num_classes = resources["num_classes"]
df_test = resources["df_test"]
tables = resources["tables"]
device = resources["device"]

with st.sidebar:
    st.header("Cấu hình Kiểm chứng")
    default_idx = available_exps.index("E5") if "E5" in available_exps else 0
    selected_exp = st.selectbox(
        "Chọn mô hình thực nghiệm",
        options=available_exps,
        index=default_idx,
        format_func=lambda eid: EXPERIMENT_SPECS[eid]["title"],
    )

    exp_row = get_master_row_metrics(tables, selected_exp)
    if exp_row is not None:
        c1, c2 = st.columns(2)
        c1.metric("Macro-F1 (Test)", f"{exp_row['Macro-F1 (%)']}%")
        c2.metric("Accuracy (Test)", f"{exp_row['Accuracy (%)']}%")
        c3, c4 = st.columns(2)
        c3.metric("Minority-10 F1", f"{exp_row['Minority-10 F1 (%)']}%")
        c4.metric("Latency", f"{exp_row['Latency (ms/ảnh)']} ms")

    st.divider()
    overlay_alpha = st.slider("Độ mờ phủ Grad-CAM (Alpha)", min_value=0.20, max_value=0.80, value=0.45, step=0.05)
    conf_threshold = st.slider("Ngưỡng cảnh báo độ tin cậy", min_value=0.40, max_value=0.98, value=0.80, step=0.02)

    st.divider()
    st.caption(f"Thiết bị suy luận: **{device.type.upper()}**" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    st.caption(f"Số lớp: **{num_classes}** | Tập Test: **{len(df_test):,}** ảnh")
    if "demo_log" not in st.session_state:
        st.session_state["demo_log"] = []
    if len(st.session_state["demo_log"]) > 0:
        ok_cnt = sum(1 for r in st.session_state["demo_log"] if r["verdict"] == "Thành công")
        st.info(f"Nhật ký kiểm chứng phiên này: **{ok_cnt}/{len(st.session_state['demo_log'])}** ca thành công")

st.title("Kiểm chứng Mô hình Chẩn đoán Bệnh Lá Cây & Giải thích Grad-CAM")
st.caption(
    "Minh họa thực nghiệm PlantVillage (38 lớp, 14 loài cây): kiểm chứng ca Thành công / Thất bại trên ảnh thực tế, "
    "tập Test, thí nghiệm tách nền E8 (Background Bias) và đối chiếu 6 mô hình E1-E6."
)

model, model_meta = get_cached_model(selected_exp, num_classes)
arch_name = EXPERIMENT_SPECS[selected_exp]["arch_name"]

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Dự đoán & Giải thích Ảnh (Upload / Test)",
    "2. Kiểm chứng Thất bại: E8 Tách nền & Cặp Nhầm lẫn",
    "3. Đối chứng 6 Mô hình (E1–E6) & Tổng hợp Kết quả",
    "4. Kiểm chứng hàng loạt",
])

with tab1:
    source_mode = st.radio(
        "Chọn nguồn ảnh đầu vào",
        options=["Chọn từ tập Test (có nhãn thật)", "Tải ảnh từ máy (ảnh thực địa / bất kỳ)", "Chụp từ Camera"],
        horizontal=True,
    )

    pil_image: Optional[Image.Image] = None
    true_idx: Optional[int] = None
    true_name: Optional[str] = None
    image_label_desc = ""

    if source_mode == "Tải ảnh từ máy (ảnh thực địa / bất kỳ)":
        uploaded = st.file_uploader("Tải lên ảnh lá cây (.jpg, .jpeg, .png, .bmp, .webp)", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")
            image_label_desc = uploaded.name
    elif source_mode == "Chụp từ Camera":
        cam_img = st.camera_input("Chụp ảnh lá cây trực tiếp")
        if cam_img is not None:
            pil_image = Image.open(cam_img).convert("RGB")
            image_label_desc = "Camera capture"
    else:
        col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
        all_classes = sorted(class_to_idx.keys())
        with col_f1:
            species_list = ["Tất cả loài"] + sorted(df_test["species"].unique().tolist())
            sel_species = st.selectbox("Lọc theo loài cây", options=species_list, key="t1_species")
        filtered_df = df_test if sel_species == "Tất cả loài" else df_test[df_test["species"] == sel_species]
        with col_f2:
            cls_options = ["Ngẫu nhiên trong nhóm lọc"] + sorted(filtered_df["class_name"].unique().tolist())
            sel_cls = st.selectbox("Lọc theo lớp bệnh", options=cls_options, format_func=lambda x: format_class_name(x) if x != "Ngẫu nhiên trong nhóm lọc" else x, key="t1_cls")
        if sel_cls != "Ngẫu nhiên trong nhóm lọc":
            filtered_df = filtered_df[filtered_df["class_name"] == sel_cls]

        if "t1_sample_pos" not in st.session_state:
            st.session_state["t1_sample_pos"] = 0
        with col_f3:
            st.write("")
            st.write("")
            if st.button("🎲 Lấy ngẫu nhiên", use_container_width=True):
                st.session_state["t1_sample_pos"] = int(np.random.randint(0, max(1, len(filtered_df))))

        if len(filtered_df) > 0:
            pick_idx = st.session_state["t1_sample_pos"] % len(filtered_df)
            row = filtered_df.iloc[pick_idx]
            pil_image = Image.open(row["file_path"]).convert("RGB")
            true_idx = int(row["class_idx"])
            true_name = str(row["class_name"])
            image_label_desc = Path(row["file_path"]).name

    if pil_image is None:
        st.info("Hãy tải lên một ảnh lá cây hoặc chọn ảnh từ tập Test để kiểm chứng dự đoán và Grad-CAM.")
    else:
        st.session_state["active_pil_image"] = pil_image
        st.session_state["active_true_idx"] = true_idx
        st.session_state["active_image_desc"] = image_label_desc

        ctrl1, ctrl2 = st.columns([2, 1])
        with ctrl1:
            cam_mode = st.radio(
                "Mục tiêu giải thích Grad-CAM",
                options=["Lớp mô hình dự đoán", "Chọn lớp cụ thể để đối chứng"],
                horizontal=True,
                key="t1_cam_mode",
            )
        target_cam_idx = None
        with ctrl2:
            if cam_mode == "Chọn lớp cụ thể để đối chứng":
                default_cam = true_idx if true_idx is not None else 0
                target_cam_idx = st.selectbox(
                    "Lớp cần giải thích",
                    options=sorted(idx_to_class.keys()),
                    index=default_cam,
                    format_func=lambda i: format_class_name(idx_to_class[i]),
                    key="t1_cam_cls",
                )

        result = explain_image(
            model=model,
            arch_name=arch_name,
            pil_img=pil_image,
            idx_to_class=idx_to_class,
            device=device,
            target_class_idx=target_cam_idx,
            overlay_alpha=overlay_alpha,
        )
        if true_idx is not None:
            if result["pred_idx"] == true_idx and result["pred_conf"] >= conf_threshold:
                st.markdown(
                    f'<div class="status-badge-ok">THÀNH CÔNG - Dự đoán: {result["pred_display"]} ({result["pred_conf"]:.2%}) | Nhãn thật: {format_class_name(true_name)}</div>',
                    unsafe_allow_html=True,
                )
            elif result["pred_idx"] == true_idx:
                st.markdown(
                    f'<div class="status-badge-warn"> ĐÚNG NHƯNG ĐỘ TIN CẬY THẤP ({result["pred_conf"]:.2%} < {conf_threshold:.0%}) - Dự đoán: {result["pred_display"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="status-badge-fail">THẤT BẠI - Dự đoán: {result["pred_display"]} ({result["pred_conf"]:.2%}) | Nhãn thật: {format_class_name(true_name)}</div>',
                    unsafe_allow_html=True,
                )
        else:
            if result["pred_conf"] >= conf_threshold and result["norm_entropy"] < 0.25:
                st.markdown(
                    f'<div class="status-badge-ok">DỰ ĐOÁN TỰ TIN: {result["pred_display"]} ({result["pred_conf"]:.2%}) - Kiểm tra Grad-CAM bên dưới xem mô hình có bám đúng vùng bệnh không</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="status-badge-warn">CẢNH BÁO BẤT ĐỊNH / NGOÀI MIỀN (Confidence {result["pred_conf"]:.2%}, Entropy chuẩn hóa {result["norm_entropy"]:.2f}) - Mô hình có dấu hiệu lúng túng với ảnh này</div>',
                    unsafe_allow_html=True,
                )

        st.write("")
        v1, v2, v3 = st.columns(3)
        with v1:
            st.image(result["input_rgb"], caption=f"1. Ảnh đầu vào 224×224 ({image_label_desc})", use_container_width=True)
        with v2:
            st.image(
                result["heatmap_rgb"],
                caption=f"2. Bản đồ nhiệt Grad-CAM ({format_class_name(result['explained_name'])})",
                use_container_width=True,
            )
        with v3:
            st.image(
                result["overlay_rgb"],
                caption=f"3. Overlay Grad-CAM - Vùng đỏ là vùng ảnh hưởng quyết định nhất",
                use_container_width=True,
            )

        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.subheader("Top-5 Xác suất dự đoán")
            fig_top5 = plot_top5_bars(result["top5"], true_class_idx=true_idx)
            st.pyplot(fig_top5, use_container_width=True)
            plt.close(fig_top5)

        with c_right:
            st.subheader("Chẩn đoán Hộp đen (Black-Box Audit)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Độ tin cậy Top-1", f"{result['pred_conf']:.2%}")
            m2.metric("Entropy chuẩn hóa", f"{result['norm_entropy']:.3f}")
            m3.metric("Độ trễ suy luận", f"{result['latency_ms']:.2f} ms")

            border_ratio = result["border_attention_ratio"]
            st.metric(
                "Tỷ lệ chú ý vùng rìa ảnh (Border Ratio)",
                f"{border_ratio:.2f}x",
                help="Tỷ lệ cường độ Grad-CAM trung bình ở viền 15% ngoài cùng so với toàn ảnh. Giá trị > 1.0 gợi ý mô hình đang dồn sự chú ý ra vùng rìa/phông nền.",
            )
            if border_ratio > 1.05:
                st.warning(" Dấu hiệu chú ý vùng rìa/nền khá cao - hãy kiểm tra xem điểm nóng đỏ có nằm ngoài phiến lá không.")
            else:
                st.success(" Vùng kích hoạt tập trung chủ yếu vào phần thân lá ở vùng trung tâm.")

            if true_idx is None:
                st.caption("Ghi nhận nhanh kết quả kiểm chứng thực tế trên ảnh tải lên:")
                b_ok, b_fail = st.columns(2)
                if b_ok.button(" Đánh dấu Thành công", use_container_width=True):
                    st.session_state["demo_log"].append({
                        "image": image_label_desc, "model": selected_exp, "pred": result["pred_display"],
                        "conf": f"{result['pred_conf']:.1%}", "verdict": "Thành công",
                    })
                    st.toast("Đã ghi nhận ca Thành công vào nhật ký phiên!")
                if b_fail.button(" Đánh dấu Thất bại", use_container_width=True):
                    st.session_state["demo_log"].append({
                        "image": image_label_desc, "model": selected_exp, "pred": result["pred_display"],
                        "conf": f"{result['pred_conf']:.1%}", "verdict": "Thất bại",
                    })
                    st.toast("Đã ghi nhận ca Thất bại vào nhật ký phiên!")

        if len(st.session_state["demo_log"]) > 0:
            with st.expander("📋 Nhật ký kiểm chứng ảnh ngoài tập Test trong phiên"):
                st.dataframe(pd.DataFrame(st.session_state["demo_log"]), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Kiểm chứng các ca Thất bại có hệ thống từ thực nghiệm RQ3")
    failure_mode = st.radio(
        "Chọn kịch bản kiểm chứng thất bại",
        options=[
            "Thí nghiệm E8: Cùng 1 chiếc lá - Ảnh gốc (Color) vs Ảnh tách nền (Segmented)",
            "Cặp bệnh hay nhầm lẫn thực tế trên tập Test (Confusion Pairs)",
        ],
        horizontal=True,
    )

    if failure_mode.startswith("Thí nghiệm E8:"):
        if resources["seg_root"] is None:
            st.warning("Không tìm thấy thư mục `raw/segmented` trên máy để đối chiếu E8.")
        else:
            st.info(
                "Ở thí nghiệm **E8**, khi dùng trực tiếp mô hình huấn luyện trên ảnh phòng thí nghiệm có nền (`color`) "
                "để suy luận trên ảnh đã xóa nền (`segmented`), **Macro-F1 giảm từ 99.59% xuống 72.46%** (Δ = -27.13%), "
                "chứng minh mô hình dựa đáng kể vào phông nền (**Background Bias**)."
            )
            col_s1, col_s2, col_s3 = st.columns([1.2, 1.2, 1.6])
            with col_s1:
                scan_n = st.selectbox("Số mẫu quét nhanh", options=[64, 128, 256], index=1)
            with col_s2:
                scan_seed = st.number_input("Seed lấy mẫu", min_value=0, max_value=9999, value=42, step=1)
            with col_s3:
                case_filter = st.selectbox(
                    "Lọc loại ca kiểm chứng",
                    options=[
                        "Chỉ ca Color ĐÚNG  → Segmented SAI  (Thất bại Background Bias)",
                        "Chỉ ca Color ĐÚNG  → Segmented ĐÚNG  (Thành công bền vững)",
                        "Tất cả cặp đã quét",
                    ],
                )

            df_pairs = find_e8_comparison_samples(selected_exp, num_classes, int(scan_n), int(scan_seed))
            if len(df_pairs) == 0:
                st.warning("Không khớp được cặp ảnh color/segmented trong mẫu vừa chọn.")
            else:
                fail_cnt = int((df_pairs["color_ok"] & (~df_pairs["seg_ok"])).sum())
                both_ok_cnt = int((df_pairs["color_ok"] & df_pairs["seg_ok"]).sum())
                m_a, m_b, m_c = st.columns(3)
                m_a.metric("Tổng cặp đã quét", f"{len(df_pairs)}")
                m_b.metric("Thành công bền vững (Đúng cả 2)", f"{both_ok_cnt} ({both_ok_cnt/len(df_pairs):.1%})")
                m_c.metric("Thất bại khi tách nền (Color  → Seg )", f"{fail_cnt} ({fail_cnt/len(df_pairs):.1%})")

                if case_filter.startswith("Chỉ ca Color ĐÚNG  → Segmented SAI"):
                    df_view = df_pairs[df_pairs["color_ok"] & (~df_pairs["seg_ok"])].reset_index(drop=True)
                elif case_filter.startswith("Chỉ ca Color ĐÚNG  → Segmented ĐÚNG"):
                    df_view = df_pairs[df_pairs["color_ok"] & df_pairs["seg_ok"]].reset_index(drop=True)
                else:
                    df_view = df_pairs

                if len(df_view) == 0:
                    st.warning("Không có ca nào thuộc bộ lọc này trong lô mẫu hiện tại. Hãy thử đổi Seed hoặc tăng số mẫu quét.")
                else:
                    sel_idx = st.selectbox(
                        "Chọn một cặp lá để soi Grad-CAM đối chiếu",
                        options=list(range(len(df_view))),
                        format_func=lambda i: (
                            f"#{i+1} | Thật: {format_class_name(df_view.iloc[i]['class_name'])} | "
                            f"Color: {'đúng' if df_view.iloc[i]['color_ok'] else 'sai'} ({df_view.iloc[i]['color_conf']:.1f}%) | "
                            f"Segmented: {'đúng' if df_view.iloc[i]['seg_ok'] else 'sai'} {format_class_name(idx_to_class[int(df_view.iloc[i]['seg_pred'])])} ({df_view.iloc[i]['seg_conf']:.1f}%)"
                        ),
                    )
                    pair_row = df_view.iloc[int(sel_idx)]
                    t_idx = int(pair_row["class_idx"])
                    with Image.open(pair_row["color_path"]) as im_c:
                        res_c = explain_image(model, arch_name, im_c, idx_to_class, device, overlay_alpha=overlay_alpha)
                    with Image.open(pair_row["segmented_path"]) as im_s:
                        res_s = explain_image(model, arch_name, im_s, idx_to_class, device, overlay_alpha=overlay_alpha)

                    st.markdown(f"**Nhãn thực tế:** `{format_class_name(pair_row['class_name'])}`")
                    st.markdown("##### Hàng 1: Ảnh gốc có phông nền (`raw/color`)")
                    c_ok = res_c["pred_idx"] == t_idx
                    st.markdown(
                        f'<div class="{"status-badge-ok" if c_ok else "status-badge-fail"}">'
                        f'{" ĐÚNG" if c_ok else " SAI"} | Dự đoán: {res_c["pred_display"]} ({res_c["pred_conf"]:.2%}) | Border Attention Ratio: {res_c["border_attention_ratio"]:.2f}x</div>',
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    r1c1, r1c2, r1c3 = st.columns(3)
                    r1c1.image(res_c["input_rgb"], caption="Color - Ảnh gốc", use_container_width=True)
                    r1c2.image(res_c["heatmap_rgb"], caption="Color - Grad-CAM", use_container_width=True)
                    r1c3.image(res_c["overlay_rgb"], caption="Color - Overlay", use_container_width=True)

                    st.markdown("##### Hàng 2: Chính chiếc lá đó sau khi xóa phông nền (`raw/segmented`)")
                    s_ok = res_s["pred_idx"] == t_idx
                    st.markdown(
                        f'<div class="{"status-badge-ok" if s_ok else "status-badge-fail"}">'
                        f'{" ĐÚNG" if s_ok else " SAI KHI TÁCH NỀN"} | Dự đoán: {res_s["pred_display"]} ({res_s["pred_conf"]:.2%}) | Border Attention Ratio: {res_s["border_attention_ratio"]:.2f}x</div>',
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    r2c1, r2c2, r2c3 = st.columns(3)
                    r2c1.image(res_s["input_rgb"], caption="Segmented - Ảnh tách nền", use_container_width=True)
                    r2c2.image(res_s["heatmap_rgb"], caption="Segmented - Grad-CAM", use_container_width=True)
                    r2c3.image(res_s["overlay_rgb"], caption="Segmented - Overlay", use_container_width=True)

                    col_t1, col_t2 = st.columns(2)
                    with col_t1:
                        st.caption("Top-5 trên ảnh `Color`")
                        st.dataframe(pd.DataFrame(res_c["top5"])[["display_name", "prob"]].assign(prob=lambda d: (d["prob"] * 100).round(2)), use_container_width=True, hide_index=True)
                    with col_t2:
                        st.caption("Top-5 trên ảnh `Segmented`")
                        st.dataframe(pd.DataFrame(res_s["top5"])[["display_name", "prob"]].assign(prob=lambda d: (d["prob"] * 100).round(2)), use_container_width=True, hide_index=True)
    else:
        confused_df = tables.get("confused")
        if confused_df is not None and len(confused_df) > 0:
            with st.expander("📊Bảng các cặp nhầm lẫn thực tế của mô hình E5 trên tập Test (rq3_top_confused_pairs.csv)", expanded=False):
                st.dataframe(confused_df, use_container_width=True, hide_index=True)

        pair_options = []
        if confused_df is not None and len(confused_df) > 0:
            for _, r in confused_df.iterrows():
                pair_options.append((r["Nhãn thực tế (True Class)"], r["Dự đoán nhầm (Predicted Class)"], int(r["Số mẫu nhầm"])))
        default_classes = sorted(class_to_idx.keys())

        if pair_options:
            sel_pair = st.selectbox(
                "Chọn cặp bệnh hay nhầm lẫn để tìm ca lỗi thực tế",
                options=list(range(len(pair_options))),
                format_func=lambda i: f"Thật: {format_class_name(pair_options[i][0])} → Nhầm sang: {format_class_name(pair_options[i][1])} ({pair_options[i][2]} mẫu trên E5)",
            )
            true_cls_pick, confused_cls_pick, _ = pair_options[int(sel_pair)]
        else:
            true_cls_pick = st.selectbox("Chọn lớp thực tế cần tìm ca lỗi", options=default_classes, format_func=format_class_name)
            confused_cls_pick = None

        df_cls_scan = find_class_errors(selected_exp, num_classes, true_cls_pick)
        wrong_df = df_cls_scan[~df_cls_scan["is_correct"]].reset_index(drop=True)
        if len(wrong_df) == 0:
            st.success(
                f"Mô hình **{selected_exp}** dự đoán ĐÚNG 100% toàn bộ {len(df_cls_scan)} mẫu Test của lớp `{format_class_name(true_cls_pick)}`! "
                "Bạn có thể đổi sang mô hình yếu hơn (như `E1` hoặc `E2`) ở thanh bên trái hoặc chọn cặp nhầm lẫn khác để xem ca sai thực tế; "
                "bên dưới hiển thị mẫu có độ tin cậy thấp nhất của lớp này."
            )
            inspect_df = df_cls_scan.head(10)
        else:
            st.warning(f"Tìm thấy **{len(wrong_df)}/{len(df_cls_scan)}** mẫu bị mô hình **{selected_exp}** dự đoán SAI ở lớp `{format_class_name(true_cls_pick)}`.")
            inspect_df = wrong_df

        if len(inspect_df) > 0:
            err_pick = st.selectbox(
                "Chọn mẫu cần phân tích Grad-CAM lớp thật vs lớp dự đoán",
                options=list(range(len(inspect_df))),
                format_func=lambda i: (
                    f"{'success' if inspect_df.iloc[i]['is_correct'] else 'error'} {Path(inspect_df.iloc[i]['file_path']).name} | "
                    f"Dự đoán: {format_class_name(inspect_df.iloc[i]['pred_name'])} ({inspect_df.iloc[i]['pred_conf']:.2f}%)"
                ),
            )
            erow = inspect_df.iloc[int(err_pick)]
            t_idx = int(erow["class_idx"])
            p_idx = int(erow["pred_idx"])
            alt_idx = p_idx if p_idx != t_idx else (class_to_idx.get(confused_cls_pick, t_idx) if confused_cls_pick else t_idx)

            with Image.open(erow["file_path"]) as im_err:
                res_pred = explain_image(model, arch_name, im_err, idx_to_class, device, target_class_idx=alt_idx, overlay_alpha=overlay_alpha)
                res_true = explain_image(model, arch_name, im_err, idx_to_class, device, target_class_idx=t_idx, overlay_alpha=overlay_alpha)

            e1_c, e2_c, e3_c = st.columns(3)
            e1_c.image(res_true["input_rgb"], caption=f"Ảnh gốc (Nhãn thật: {format_class_name(idx_to_class[t_idx])})", use_container_width=True)
            e2_c.image(res_true["overlay_rgb"], caption=f"Grad-CAM cho Lớp Thật ({format_class_name(idx_to_class[t_idx])})", use_container_width=True)
            e3_c.image(res_pred["overlay_rgb"], caption=f"Grad-CAM cho Lớp Đối chứng/Dự đoán ({format_class_name(idx_to_class[alt_idx])})", use_container_width=True)

with tab3:
    st.subheader("Đối chứng đồng thời 6 mô hình (E1 – E6) trên cùng 1 ảnh")
    cmp_source = st.radio(
        "Chọn ảnh để so sánh 6 mô hình",
        options=["Dùng ảnh đang chọn ở Tab 1", "Chọn ngẫu nhiên 1 mẫu Test từ dataset"],
        horizontal=True,
    )

    cmp_pil: Optional[Image.Image] = None
    cmp_true_idx: Optional[int] = None
    cmp_desc = ""

    if cmp_source == "Dùng ảnh đang chọn ở Tab 1" and "active_pil_image" in st.session_state:
        cmp_pil = st.session_state["active_pil_image"]
        cmp_true_idx = st.session_state.get("active_true_idx")
        cmp_desc = st.session_state.get("active_image_desc", "Ảnh từ Tab 1")
    else:
        if "t3_sample_pos" not in st.session_state:
            st.session_state["t3_sample_pos"] = 42
        if st.button("Đổi ngẫu nhiên ảnh Test khác"):
            st.session_state["t3_sample_pos"] = int(np.random.randint(0, len(df_test)))
        t3_row = df_test.iloc[st.session_state["t3_sample_pos"] % len(df_test)]
        cmp_pil = Image.open(t3_row["file_path"]).convert("RGB")
        cmp_true_idx = int(t3_row["class_idx"])
        cmp_desc = Path(t3_row["file_path"]).name

    if cmp_pil is not None:
        st.caption(f"Ảnh đang đối chứng: **{cmp_desc}**" + (f" | Nhãn thật: **{format_class_name(idx_to_class[cmp_true_idx])}**" if cmp_true_idx is not None else ""))
        if st.button("Chạy suy luận & Grad-CAM trên cả 6 mô hình (E1-E6)", type="primary"):
            cmp_results = []
            with st.spinner("Đang chạy 6 mô hình & trích xuất Grad-CAM..."):
                for eid in available_exps:
                    m_i, _ = get_cached_model(eid, num_classes)
                    a_i = EXPERIMENT_SPECS[eid]["arch_name"]
                    r_i = explain_image(m_i, a_i, cmp_pil, idx_to_class, device, overlay_alpha=overlay_alpha)
                    status_str = "-"
                    if cmp_true_idx is not None:
                        status_str = "Đúng" if r_i["pred_idx"] == cmp_true_idx else "Sai"
                    cmp_results.append({
                        "exp_id": eid,
                        "title": EXPERIMENT_SPECS[eid]["title"],
                        "pred_display": r_i["pred_display"],
                        "conf_pct": round(r_i["pred_conf"] * 100.0, 2),
                        "latency_ms": r_i["latency_ms"],
                        "border_ratio": r_i["border_attention_ratio"],
                        "status": status_str,
                        "overlay_rgb": r_i["overlay_rgb"],
                    })

            df_cmp = pd.DataFrame([
                {
                    "Mô hình": r["title"],
                    "Dự đoán": r["pred_display"],
                    "Độ tin cậy (%)": r["conf_pct"],
                    "Latency (ms)": r["latency_ms"],
                    "Border Ratio": r["border_ratio"],
                    "Kết quả": r["status"],
                }
                for r in cmp_results
            ])
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)

            cols_grid = st.columns(3)
            for idx_g, r in enumerate(cmp_results):
                with cols_grid[idx_g % 3]:
                    st.image(
                        r["overlay_rgb"],
                        caption=f"{r['exp_id']} ({r['status']}) - {r['pred_display']} ({r['conf_pct']:.1f}%)",
                        use_container_width=True,
                    )

    st.divider()
    st.subheader("Tổng hợp kết quả thực nghiệm chính thức (E1 – E8)")
    if "master" in tables:
        st.dataframe(tables["master"], use_container_width=True, hide_index=True)

    fig_specs = [
        ("RQ1: Tốc độ hội tụ & Đánh đổi Macro-F1 vs Latency", "rq1_convergence_and_tradeoff.png"),
        ("RQ2: Ablation Study (Augmentation & Weighted Loss trên lớp hiếm)", "rq2_ablation_minority_analysis.png"),
        ("RQ3a: Ma trận nhầm lẫn nhóm 10 lớp Cà chua (E5)", "rq3_tomato_confusion_matrix.png"),
        ("RQ3b: Bản đồ chú ý Grad-CAM mẫu bệnh Cà chua (E5)", "rq3_gradcam_tomato.png"),
        ("RQ3c: Đối chiếu E8 (Color vs Segmented)", "rq3_e8_color_vs_segmented.png"),
    ]
    with st.expander("Xem lại toàn bộ biểu đồ 300 DPI từ Notebook 02"):
        for title_f, fname_f in fig_specs:
            fpath = FIG_DIR / fname_f
            if fpath.exists():
                st.markdown(f"**{title_f}**")
                st.image(str(fpath), use_container_width=True)

with tab4:
    st.subheader("Kiểm chứng nhiều ảnh trong một lượt")
    st.caption(
        "Chọn nhiều ảnh JPG, PNG, BMP hoặc WEBP cùng lúc. Có thể tải CSV mẫu để gắn nhãn thật; "
        "dự đoán chạy theo batch, Grad-CAM chỉ tính cho ảnh bạn chọn để xem chi tiết."
    )

    uploaded_batch = st.file_uploader(
        "Chọn nhiều ảnh từ máy",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_images",
    )
    uploaded_labels = st.file_uploader(
        "CSV nhãn thật (không bắt buộc)",
        type=["csv"],
        help="CSV gồm hai cột filename,class_name; tên lớp phải khớp class_mapping.json.",
        key="batch_labels",
    )
    batch_size = st.select_slider(
        "Số ảnh mỗi batch",
        options=[1, 4, 8, 16, 32],
        value=16,
        help="Giảm batch size nếu máy thiếu bộ nhớ GPU.",
    )

    uploaded_payloads = [
        (uploaded.name, uploaded.getvalue())
        for uploaded in uploaded_batch
    ] if uploaded_batch else []
    label_payload = uploaded_labels.getvalue() if uploaded_labels is not None else b""
    batch_signature = (
        selected_exp,
        int(batch_size),
        float(conf_threshold),
        tuple((name, hashlib.sha256(payload).hexdigest()) for name, payload in uploaded_payloads),
        hashlib.sha256(label_payload).hexdigest() if label_payload else "",
    )
    signature_key = hashlib.sha256(repr(batch_signature).encode("utf-8")).hexdigest()[:16]

    if uploaded_payloads:
        st.caption(f"Đã chọn {len(uploaded_payloads)} tệp. Dự đoán hiện dùng mô hình **{selected_exp}**.")
        template = pd.DataFrame({
            "filename": [name for name, _ in uploaded_payloads],
            "class_name": [""] * len(uploaded_payloads),
        })
        st.download_button(
            "Tải CSV mẫu để nhập nhãn thật",
            data=template.to_csv(index=False).encode("utf-8-sig"),
            file_name="plantvillage_labels_template.csv",
            mime="text/csv",
        )

    run_batch = st.button(
        "Chạy dự đoán cho toàn bộ ảnh đã chọn",
        type="primary",
        disabled=not uploaded_payloads,
        use_container_width=True,
    )
    if run_batch:
        try:
            label_by_name = parse_batch_labels(uploaded_labels, class_to_idx) if uploaded_labels is not None else {}
            duplicate_names = pd.Index([name for name, _ in uploaded_payloads]).duplicated().any()
            if duplicate_names and label_by_name:
                raise ValueError("Có tên tệp trùng nhau; đổi tên ảnh để ghép nhãn CSV chính xác.")

            valid_images = []
            valid_source_indices = []
            unreadable = []
            for source_index, (filename, payload) in enumerate(uploaded_payloads):
                try:
                    with Image.open(BytesIO(payload)) as image:
                        valid_images.append(image.convert("RGB"))
                    valid_source_indices.append(source_index)
                except Exception:
                    unreadable.append(filename)

            if not valid_images:
                st.error("Không đọc được ảnh nào trong các tệp đã chọn.")
            else:
                start_time = time.perf_counter()
                with st.spinner(f"Đang dự đoán {len(valid_images)} ảnh bằng {selected_exp}..."):
                    predictions, confidences, entropies = predict_pil_images(
                        model,
                        valid_images,
                        device,
                        batch_size=int(batch_size),
                    )
                elapsed_seconds = time.perf_counter() - start_time

                rows = []
                for result_index, source_index in enumerate(valid_source_indices):
                    filename = uploaded_payloads[source_index][0]
                    pred_idx = int(predictions[result_index])
                    confidence = float(confidences[result_index])
                    true_name = label_by_name.get(filename)
                    true_idx = class_to_idx.get(true_name) if true_name is not None else None
                    is_correct = pred_idx == true_idx if true_idx is not None else None
                    if is_correct is True:
                        status = "Đúng"
                    elif is_correct is False:
                        status = "Sai"
                    elif confidence < conf_threshold:
                        status = "Độ tin cậy thấp"
                    else:
                        status = "Chưa có nhãn"

                    rows.append({
                        "filename": filename,
                        "pred_idx": pred_idx,
                        "pred_name": idx_to_class[pred_idx],
                        "confidence_pct": round(confidence * 100, 2),
                        "entropy_normalized": round(float(entropies[result_index]), 4),
                        "true_name": true_name or "",
                        "status": status,
                        "_correct": is_correct,
                        "_low_confidence": confidence < conf_threshold,
                        "_source_index": source_index,
                    })

                st.session_state["batch_prediction_result"] = {
                    "signature": signature_key,
                    "data": pd.DataFrame(rows),
                    "elapsed_seconds": elapsed_seconds,
                    "unreadable": unreadable,
                }
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(str(exc))

    batch_result = st.session_state.get("batch_prediction_result")
    if batch_result and batch_result["signature"] == signature_key:
        batch_df = batch_result["data"]
        if batch_result["unreadable"]:
            st.warning("Không đọc được: " + ", ".join(batch_result["unreadable"]))

        labeled_df = batch_df[batch_df["_correct"].notna()]
        low_confidence_count = int(batch_df["_low_confidence"].sum())
        metric_cols = st.columns(4)
        metric_cols[0].metric("Ảnh đã dự đoán", len(batch_df))
        metric_cols[1].metric("Độ tin cậy thấp", low_confidence_count)
        metric_cols[2].metric(
            "Độ chính xác có nhãn",
            f"{labeled_df['_correct'].mean():.1%}" if len(labeled_df) else "Chưa có nhãn",
            help=f"Tính trên {len(labeled_df)} ảnh có nhãn CSV khớp tên tệp.",
        )
        metric_cols[3].metric("Thời gian dự đoán", f"{batch_result['elapsed_seconds']:.2f} giây")

        filter_choice = st.selectbox(
            "Lọc kết quả",
            options=["Tất cả ảnh", "Chỉ ảnh dự đoán sai", "Chỉ ảnh độ tin cậy thấp", "Chỉ ảnh chưa có nhãn"],
            key="batch_result_filter",
        )
        if filter_choice == "Chỉ ảnh dự đoán sai":
            visible_df = batch_df[batch_df["_correct"] == False]
        elif filter_choice == "Chỉ ảnh độ tin cậy thấp":
            visible_df = batch_df[batch_df["_low_confidence"]]
        elif filter_choice == "Chỉ ảnh chưa có nhãn":
            visible_df = batch_df[batch_df["_correct"].isna()]
        else:
            visible_df = batch_df

        visible_columns = [
            "filename", "pred_name", "confidence_pct", "entropy_normalized", "true_name", "status",
        ]
        st.dataframe(visible_df[visible_columns], use_container_width=True, hide_index=True)
        st.download_button(
            "Tải kết quả CSV",
            data=batch_df[visible_columns].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"plantvillage_{selected_exp}_batch_results.csv",
            mime="text/csv",
        )

        if len(visible_df):
            selected_result_index = st.selectbox(
                "Chọn ảnh để xem Grad-CAM",
                options=visible_df.index.tolist(),
                format_func=lambda i: (
                    f"{batch_df.loc[i, 'filename']} | {batch_df.loc[i, 'status']} | "
                    f"{batch_df.loc[i, 'pred_name']} ({batch_df.loc[i, 'confidence_pct']:.1f}%)"
                ),
                key="batch_cam_image",
            )
            selected_row = batch_df.loc[selected_result_index]
            selected_upload = uploaded_batch[int(selected_row["_source_index"])]
            with Image.open(BytesIO(selected_upload.getvalue())) as image:
                selected_image = image.convert("RGB")

            target_options = {"Lớp mô hình dự đoán": int(selected_row["pred_idx"])}
            if selected_row["true_name"]:
                true_idx = class_to_idx.get(str(selected_row["true_name"]))
                if true_idx is not None and true_idx != int(selected_row["pred_idx"]):
                    target_options["Nhãn thật trong CSV"] = int(true_idx)
            target_label = st.selectbox(
                "Lớp mục tiêu Grad-CAM",
                options=list(target_options),
                key="batch_cam_target",
            )
            target_idx = target_options[target_label]
            cam_key = (signature_key, int(selected_result_index), target_idx)
            if st.button("Tính Grad-CAM cho ảnh này", type="primary", key=f"batch_cam_run_{signature_key}_{selected_result_index}_{target_idx}"):
                with st.spinner("Đang tính Grad-CAM cho ảnh được chọn..."):
                    cam_result = explain_image(
                        model,
                        arch_name,
                        selected_image,
                        idx_to_class,
                        device,
                        target_class_idx=target_idx,
                        overlay_alpha=overlay_alpha,
                    )
                cam_cache = st.session_state.setdefault("batch_cam_cache", {})
                cam_cache[cam_key] = cam_result
                while len(cam_cache) > 12:
                    cam_cache.pop(next(iter(cam_cache)))

            cam_result = st.session_state.get("batch_cam_cache", {}).get(cam_key)
            if cam_result:
                st.markdown(f"**Dự đoán:** {cam_result['pred_display']} ({cam_result['pred_conf']:.2%})")
                image_cols = st.columns(3)
                image_cols[0].image(cam_result["input_rgb"], caption="Ảnh đầu vào", use_container_width=True)
                image_cols[1].image(cam_result["heatmap_rgb"], caption="Grad-CAM", use_container_width=True)
                image_cols[2].image(cam_result["overlay_rgb"], caption="Ảnh phủ Grad-CAM", use_container_width=True)
                top5_df = pd.DataFrame(cam_result["top5"])[["display_name", "prob"]].copy()
                top5_df["probability_pct"] = (top5_df.pop("prob") * 100).round(2)
                st.dataframe(top5_df, use_container_width=True, hide_index=True)
