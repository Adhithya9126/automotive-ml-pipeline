from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_IMG_DIR = ROOT / "data" / "raw" / "cars"
DATA_TELEMETRY_CSV = ROOT / "data" / "raw" / "telemetry.csv"
ARTIFACTS = ROOT / "artifacts"


def ensure_dirs() -> None:
    DATA_IMG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)


def get_venv_python() -> str:
    """Return the workspace virtualenv Python path when present, else current interpreter."""
    if platform.system() == "Windows":
        venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = ROOT / ".venv" / "bin" / "python"
    return str(venv_python) if venv_python.exists() else sys.executable


def run_command(cmd):
    if cmd and cmd[0] == sys.executable:
        cmd = [get_venv_python()] + cmd[1:]
    try:
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=env,
        )
        return proc.returncode, proc.stdout + proc.stderr
    except Exception as exc:
        return 1, str(exc)


def read_metrics_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_eval_summary(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def main() -> None:
    st.set_page_config(page_title="Automotive ML Pipeline Dashboard", layout="wide")
    ensure_dirs()

    st.sidebar.title("Pipeline")
    phase = st.sidebar.selectbox("Phase", ["ae", "vae", "dcgan", "attention"])

    st.sidebar.markdown("### Inputs")
    if phase in {"ae", "vae", "dcgan"}:
        st.sidebar.write(f"Upload car images (saved to `{DATA_IMG_DIR}`)")
        uploaded = st.sidebar.file_uploader(
            "Upload images",
            accept_multiple_files=True,
            type=["png", "jpg", "jpeg", "bmp"],
        )
        if uploaded and st.sidebar.button("Save images to dataset"):
            for f in uploaded:
                dest = DATA_IMG_DIR / Path(f.name).name
                with dest.open("wb") as out:
                    shutil.copyfileobj(f, out)
            st.sidebar.success(f"Saved {len(uploaded)} files to {DATA_IMG_DIR}")
    else:
        st.sidebar.write(
            "Upload a telemetry CSV (`data/raw/telemetry.csv`) or leave empty to use synthetic data."
        )
        csv_upload = st.sidebar.file_uploader("Upload telemetry CSV", type=["csv"])
        if csv_upload is not None and st.sidebar.button("Save telemetry CSV"):
            DATA_TELEMETRY_CSV.parent.mkdir(parents=True, exist_ok=True)
            with DATA_TELEMETRY_CSV.open("wb") as out:
                shutil.copyfileobj(csv_upload, out)
            st.sidebar.success(f"Saved telemetry CSV to {DATA_TELEMETRY_CSV}")

    st.sidebar.markdown("### Actions")
    train_btn = st.sidebar.button("Train")
    eval_btn = st.sidebar.button("Evaluate")

    st.title("Automotive ML Pipeline Dashboard")
    st.markdown(
        "Use the sidebar to upload inputs and run training or evaluation. "
        "Outputs and metrics appear below."
    )

    if train_btn:
        with st.spinner("Training started..."):
            cmd = [sys.executable, "scripts/train_phase.py", "--phase", phase]
            code, out = run_command(cmd)
        if code == 0:
            st.success("Training finished")
        else:
            st.error("Training failed")
        st.code(out)

    if eval_btn:
        with st.spinner("Evaluating..."):
            cmd = [sys.executable, "scripts/evaluate.py", "--phase", phase]
            code, out = run_command(cmd)
        if code == 0:
            st.success("Evaluation finished")
        else:
            st.error("Evaluation failed")
        st.code(out)

    artifact_dir = ARTIFACTS / phase
    eval_summary = read_eval_summary(artifact_dir / "eval_metrics.json")
    if eval_summary:
        st.subheader("Evaluation Summary")
        st.json(eval_summary)

    rows = read_metrics_csv(artifact_dir / "metrics.csv")
    if rows:
        st.subheader("Training Metrics (latest)")
        st.table(rows[-10:])
        numeric_cols = [k for k in rows[0].keys() if k != "epoch"]
        if numeric_cols:
            chart_data = {
                col: [float(r[col]) for r in rows if r.get(col) not in (None, "")]
                for col in numeric_cols
            }
            st.line_chart(chart_data)

    st.subheader("Artifacts")
    if phase in {"ae", "vae"}:
        recon = artifact_dir / "reconstruction.png"
        if recon.exists():
            st.image(str(recon), caption="Reconstruction")
        else:
            st.info("No reconstruction image found. Run Evaluate.")
    elif phase == "dcgan":
        gen = artifact_dir / "generated.png"
        if gen.exists():
            st.image(str(gen), caption="Generated samples")
        else:
            st.info("No generated image found. Run Evaluate.")
    else:
        att = artifact_dir / "attention_heatmap.png"
        if att.exists():
            st.image(str(att), caption="Attention heatmap")
        else:
            st.info("No attention heatmap found. Run Evaluate.")


if __name__ == "__main__":
    main()
