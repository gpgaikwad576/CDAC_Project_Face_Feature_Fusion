import streamlit as st
import os
import subprocess
from PIL import Image

# Global Configuration
BASE_DIR = r"C:\Users\jadha\Desktop\inference"

MODELS = {
    "Inswapper": {
        "dir": os.path.join(BASE_DIR, "inswapper_inf"),
        "script": "inswapper_demo1.py",
        "out_flag": "--output",
        "res_path": os.path.join("inswapper_inf", "result.jpg"),
        "args": []
    },
    # "ReSwapper": {
    #     "dir": os.path.join(BASE_DIR, "re_main_inf"),
    #     "script": "swap.py",
    #     "out_flag": "--outputPath",
    #     "res_path": os.path.join("re_main_inf", "re_main_inf", "result.jpg"),
    #     "args": ["--modelPath", os.path.join(BASE_DIR, "re_main_inf", "reswapper_256-1567500.pth")]
    # },
    "Our Approach": {
        "dir": os.path.join(BASE_DIR, "Project"),
        "script": "inf_gan.py",
        "out_flag": "--output",
        "res_path": os.path.join("Project", "output.jpg"),
        "args": [
            "--model_path", os.path.join(BASE_DIR, "Project", "87000_net_G.pth"),
            "--arcface_path", os.path.join(BASE_DIR, "Project", "arcface_w600k_r50.pth")
        ]
    }
}

st.set_page_config(layout="wide", page_title="Face Fusion Comparison Lab")
st.title("🎭 Face Fusion Dashboard")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Project Inputs")
    t_file = st.file_uploader("Upload Target (Base)", type=['webp', 'jpg', 'png'])
    s_file = st.file_uploader("Upload Source (Face)", type=['jpg', 'png'])
    st.divider()
    run_all = st.button("🚀 Execute All Inferences", use_container_width=True)

# --- Processing Logic ---
if t_file and s_file:
    if run_all:
        with st.status("Processing Models...", expanded=True) as status:
            for name, cfg in MODELS.items():
                st.write(f"Running {name}...")

                t_path = os.path.join(cfg["dir"], "target.webp")
                s_path = os.path.join(cfg["dir"], "source.jpg")
                o_path = os.path.join(BASE_DIR, cfg["res_path"])

                with open(t_path, "wb") as f: f.write(t_file.getbuffer())
                with open(s_path, "wb") as f: f.write(s_file.getbuffer())

                cmd = [
                          "python", os.path.join(cfg["dir"], cfg["script"]),
                          "--target", t_path,
                          "--source", s_path,
                          cfg["out_flag"], o_path
                      ] + cfg["args"]

                subprocess.run(cmd, cwd=cfg["dir"])

            status.update(label="Inferences Complete!", state="complete")

    # --- ROW 1: Source and Target ---
    st.subheader("Step 1: Reference Inputs")
    row1_cols = st.columns([1, 1, 2])  # 2 equal columns for images, 1 empty for spacing
    with row1_cols[0]:
        st.markdown("**Source Face**")
        st.image(s_file, use_container_width=True)
    with row1_cols[1]:
        st.markdown("**Target Scene**")
        st.image(t_file, use_container_width=True)

    st.divider()

    # --- ROW 2: All Inference Results ---
    st.subheader("Step 2: Model Inference Results")
    row2_cols = st.columns(len(MODELS))

    for i, (name, cfg) in enumerate(MODELS.items()):
        full_res_path = os.path.join(BASE_DIR, cfg["res_path"])
        with row2_cols[i]:
            st.markdown(f"### {name}")
            if os.path.exists(full_res_path):
                st.image(Image.open(full_res_path), use_container_width=True)
                st.caption(f"Path: {cfg['res_path']}")
            else:
                st.info("Output pending... Click 'Execute All' to generate.")

else:
    st.warning("Please upload both source and target images to begin comparison.")