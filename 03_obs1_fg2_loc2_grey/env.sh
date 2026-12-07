# Source me:  source env.sh
BUNDLE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export BUNDLE_DIR
if [ -n "${COLAB_RELEASE_TAG:-}" ] || [ -n "${COLAB_GPU:-}" ] || [ -d /content/drive/MyDrive ]; then
  # Google Colab: persistent things on Drive, data extracted to the VM disk by colab_setup.sh, official code cloned per session
  export ON_COLAB=1
  export CVL_ROOT=${CVL_ROOT:-/content/drive/MyDrive/CVL}
  export KITTI_ROOT=${KITTI_ROOT:-/content/KITTI}
  export LOCAL_DATA=${LOCAL_DATA:-0}
  export GEOFLOW_DIR=${GEOFLOW_DIR:-/content/GeoFlow}
  export VENV=${VENV:-/nonexistent}; export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/.cache/pip}
fi
export CVL_ROOT=${CVL_ROOT:-$HOME/CVL}                       # Lambda NFS folder
export KITTI_ROOT=${KITTI_ROOT:-$CVL_ROOT/KITTI}             # prepared data (satmap/, raw_data/, *_files.txt)
export LOCAL_KITTI=${LOCAL_KITTI:-/tmp/KITTI_local}          # copy on the instance disk for fast reading
export LOCAL_DATA=${LOCAL_DATA:-1}                           # 1 = train/eval from the local copy
export GEOFLOW_DIR=${GEOFLOW_DIR:-$CVL_ROOT/GeoFlow}
export GEOFLOW_COMMIT=${GEOFLOW_COMMIT:-a2bff68c6361ff1b510400250d2d8fef194a3018}
export VENV=${VENV:-$CVL_ROOT/venv_geoflow}
export RUNS=${RUNS:-$CVL_ROOT/geoflow_kitti_runs}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$CVL_ROOT/.cache/pip}
export HF_HOME=$CVL_ROOT/.cache/huggingface
export TORCH_HOME=$CVL_ROOT/.cache/torch
export PYTHONPATH=$GEOFLOW_DIR:$BUNDLE_DIR${PYTHONPATH:+:$PYTHONPATH}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
data_root() { if [ "$LOCAL_DATA" = 1 ] && [ -f "$LOCAL_KITTI/.complete" ]; then echo "$LOCAL_KITTI"; else echo "$KITTI_ROOT"; fi; }
