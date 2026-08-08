"""photo_match · 图像匹配可视化界面（Streamlit）

用法：
  D:\\anaconda3\\envs\\pointnet++\\python.exe -m streamlit run app.py

功能：
  1. 上传多张参考图（query，可多选）
  2. 上传若干图库图（gallery，可多选）
  3. 一键匹配：每张参考图在图库中 DINOv2 全局召回 Top-K + 局部特征精排
  4. 按参考图分组展示：判定 / 余弦相似度 / 内点数，匹配的画定位框
  可选：启用 YOLO 检测，对图库图先裁剪实例再匹配（找图中同类物体）
"""
import os
import sys

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.pipeline.pipeline import MatchPipeline, load_config   # noqa: E402
from src.utils.visualize import draw_localization              # noqa: E402

st.set_page_config(page_title="photo_match · 图像匹配", page_icon="🧩", layout="wide")


# ---------- 模型缓存 ----------
# version 用于强制刷新：pipeline 接口/类变更时递增，避免热重载后
# cache_resource 仍返回旧类实例（Python 模块缓存不会随热重载更新）。
PIPELINE_VERSION = "2"


@st.cache_resource
def get_pipeline(cfg_hash, version):
    return MatchPipeline()


def file_to_img(f):
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图片: {f.name}")
    return img


def bgr_to_st(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render_result_table(results):
    rows = [dict(图库图=r["name"], 全局相似度=round(r["cos"], 3), 内点数=r["inliers"],
                 内点比例=round(r["ratio"], 2),
                 判定="✅ 匹配" if r["matched"] else "❌ 未匹配") for r in results]
    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------- 侧边栏 ----------
st.sidebar.title("🧩 photo_match")
cfg = load_config()
cfg["env"]["device"] = st.sidebar.selectbox("推理设备", ["auto", "cuda", "cpu"], index=0)
cfg["model"]["local_backend"] = st.sidebar.selectbox("局部特征后端", ["sift", "aliked"], index=0)
cfg["detect"]["enabled"] = st.sidebar.toggle("启用 YOLO 检测（找图中同类物体）",
                                             value=cfg["detect"]["enabled"])
cfg["index"]["top_k"] = st.sidebar.slider("每张参考图精排候选数 Top-K", 1, 10,
                                          int(cfg["index"]["top_k"]))
cfg["matching"]["min_inliers"] = st.sidebar.slider("精排：最小内点数", 5, 60,
                                                   cfg["matching"]["min_inliers"])
cfg["matching"]["global_threshold"] = st.sidebar.slider(
    "召回：全局相似度阈值", 0.30, 0.90,
    float(cfg["matching"]["global_threshold"]), 0.01)
cfg["matching"]["min_inlier_ratio"] = st.sidebar.slider(
    "精排：最小内点比例", 0.05, 0.60,
    float(cfg["matching"]["min_inlier_ratio"]), 0.01)

st.sidebar.markdown("---")
st.sidebar.subheader("拼接")
cfg["stitch_mode"] = st.sidebar.radio("拼接模式", ["auto", "feature(SIFT)", "translate"],
                                       index=0, key="stitch_mode_radio")
st.sidebar.caption("auto：先尝试 SIFT 特征拼接（≥2 张重叠），失败回退平移相接。")

st.sidebar.markdown("---")
st.sidebar.caption("匹配判定：全局相似度≥阈值 且 内点数≥阈值 且 内点比例≥阈值。")


# ---------- 主区 ----------
st.title("图像匹配：多参考图在图库中匹配")
st.caption("每张参考图 → 图库 FAISS 全局召回 Top-K → 局部特征几何验证。支持局部溯源 / 以图找图 / 同类物体定位")

col_q, col_g = st.columns(2)
with col_q:
    q_files = st.file_uploader("① 参考图（可多选）", type=["png", "jpg", "jpeg", "bmp", "webp"],
                               accept_multiple_files=True)
with col_g:
    g_files = st.file_uploader("② 图库图（可多选）", type=["png", "jpg", "jpeg", "bmp", "webp"],
                               accept_multiple_files=True)

# ---------- 拼接功能区 ----------
if "stitched" not in st.session_state:
    st.session_state.stitched = []   # list[(name, bgr)] 拼接结果自动入图库

st.divider()
st.markdown("### 🔗 拼接图库图")
st.caption("把图库图拼成一张全景，结果自动加入图库，可直接用于上方匹配。有重叠 → SIFT 特征拼接；无重叠 → 平移相接。")

with st.expander("拼接选项", expanded=False):
    c1, c2 = st.columns([2, 3])
    with c1:
        stitch_go = st.button("🧩 执行拼接", type="secondary", key="stitch_go")
    with c2:
        st.caption(f"当前模式：{cfg['stitch_mode']}（auto = SIFT 失败自动回退平移）")

if stitch_go:
    if not g_files:
        st.warning("请先上传要拼接的图库图（② 图库图）")
        st.stop()
    from src.stitch.feature_stitch import FeatureStitcher
    from src.stitch.translate_stitch import TranslateStitcher

    imgs = [file_to_img(f) for f in g_files]
    mode = cfg["stitch_mode"]
    pano, meta, used_mode = None, None, "none"
    with st.spinner("拼接中 ..."):
        if mode in ("auto", "feature(SIFT)"):
            pano, meta = FeatureStitcher().stitch(imgs)
            if pano is not None:
                used_mode = "feature(SIFT)"
        if pano is None and mode in ("auto", "translate"):
            pano, meta = TranslateStitcher().stitch(imgs)
            used_mode = "translate"
    if pano is None:
        st.error(f"拼接失败：{meta.get('reason', '未知原因')}。请确认图片有重叠区域，或属于同一张图被裁剪。")
    else:
        name = f"stitch_{len(st.session_state.stitched) + 1}.png"
        st.session_state.stitched.append((name, pano))
        st.success(f"拼接成功（模式：{used_mode} · {pano.shape[1]}×{pano.shape[0]}），已加入图库，可直接匹配")
        st.image(bgr_to_st(pano), caption=f"拼接结果：{name}", use_container_width=True)

# 历史拼接结果（折叠展示，避免页面过长）
with st.expander(f"🗂 已拼接图库（{len(st.session_state.stitched)} 张）", expanded=False):
    for _name, _img in st.session_state.stitched:
        st.image(bgr_to_st(_img), caption=f"图库拼接图：{_name}", use_container_width=True)
    if st.session_state.stitched and st.button("🗑 清空拼接结果", key="clear_stitch"):
        st.session_state.stitched = []
        st.rerun()

st.divider()

run = st.button("🚀 开始匹配", type="primary", use_container_width=True)

if run:
    if not q_files:
        st.warning("请至少上传一张参考图")
        st.stop()
    if not g_files and not st.session_state.stitched:
        st.warning("请上传图库图或先拼接出图库图")
        st.stop()

    with st.spinner("加载模型并匹配中 ..."):
        pipe = get_pipeline(hash(repr(cfg)), PIPELINE_VERSION)
        queries = [(f.name, file_to_img(f)) for f in q_files]
        # 图库 = 上传图 + 拼接结果（拼接图自动参与匹配）
        gallery = [(f.name, file_to_img(f)) for f in g_files] + list(st.session_state.stitched)
        results_map = pipe.match_multi_queries(queries, gallery,
                                               top_k=cfg["index"]["top_k"])

    n_total = len(gallery)
    n_query = len(queries)
    st.success(f"完成：参考图 {n_query} 张 × 图库 {n_total} 张"
               f"（{'启用检测' if cfg['detect']['enabled'] else '整图匹配'}，"
               f"后端 {cfg['model']['local_backend']}，Top-K={cfg['index']['top_k']}）")

    # 总览：每个参考图匹配了几张
    overview = [dict(参考图=q, 图库张数=info["total"], 匹配张数=info["matched"])
                for q, info in results_map.items()]
    st.subheader("总览")
    st.dataframe(overview, use_container_width=True, hide_index=True)

    # 按参考图分 tab 展示详情
    st.subheader("匹配详情")
    tabs = st.tabs([f"{qname}" for qname in results_map])
    qimg_map = dict(queries)
    for tab, (qname, info) in zip(tabs, results_map.items()):
        qimg = qimg_map[qname]
        with tab:
            st.markdown(f"**图库 {info['total']} 项 · 精排 Top-{len(info['results'])} · 匹配 {info['matched']} 项**")
            if not info["results"]:
                st.info("图库为空或未召回候选。")
                continue
            render_result_table(info["results"])
            for r in info["results"]:
                with st.expander(f"{r['name']} — {'✅ 匹配' if r['matched'] else '❌ 未匹配'}"
                                 f"（cos={r['cos']:.3f}, inlier={r['inliers']}）"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(bgr_to_st(qimg),
                                 caption="参考图", use_container_width=True)
                    with c2:
                        cand = r["crop"]
                        if r["matched"] and r["H"] is not None:
                            vis = draw_localization(cand, qimg,
                                                    dict(H=r["H"], inliers=r["inliers"]))
                            st.image(bgr_to_st(vis), caption="图库图（红框=参考图对应区域）",
                                     use_container_width=True)
                        else:
                            st.image(bgr_to_st(cand), caption="图库图（未匹配）", use_container_width=True)
                    st.caption(f"全局相似度 {r['cos']:.3f} · 匹配对 {r['good']} · 内点 {r['inliers']} · 内点比例 {r['ratio']:.2f}")
