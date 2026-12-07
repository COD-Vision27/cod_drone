#!/usr/bin/env bash
# Deploy SSH key, sync Sim/, create Python 3.12 + Isaac Sim/Lab env, and verify cloud readiness.
#
# Usage:
#   ./Sim/scripts/training/setup_cloud.sh 30195
#   ./Sim/scripts/training/setup_cloud.sh --port 30195 --host 183.147.142.40

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

HOST="120.209.70.195"
PORT="30580"
USER_NAME="root"
KEY_PATH="${HOME}/.ssh/airplan_cloud_ed25519"
REMOTE_ROOT="/root/gpufree-data"
SKIP_VERIFY=0

usage() {
  cat <<'EOF'
Usage: setup_cloud.sh [OPTIONS] <PORT>

Options:
  --port <PORT>          SSH port of the cloud instance (or pass as 1st positional arg)
  --host <HOST>          Cloud SSH host (default: 183.147.142.40)
  --user <USER>          SSH user (default: root)
  --key <PATH>           SSH private key path (default: ~/.ssh/airplan_cloud_ed25519)
  --remote-root <PATH>   Persistent data root on cloud (default: /root/gpufree-data)
  --skip-verify          Skip remote pytest / map verify / pipeline dry-run
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --host)
      HOST="${2:?missing value for --host}"
      shift 2
      ;;
    --user)
      USER_NAME="${2:?missing value for --user}"
      shift 2
      ;;
    --key)
      KEY_PATH="${2:?missing value for --key}"
      shift 2
      ;;
    --remote-root)
      REMOTE_ROOT="${2:?missing value for --remote-root}"
      shift 2
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${PORT}" ]]; then
        PORT="$1"
        shift
      else
        echo "Unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
done

if [[ -z "${PORT}" ]]; then
  echo "Error: cloud SSH port is required." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "${KEY_PATH}.pub" ]]; then
  echo "Error: public key not found at ${KEY_PATH}.pub" >&2
  exit 1
fi

REMOTE="${USER_NAME}@${HOST}"
CTL_SOCK="/tmp/airplan_ssh_${$}.sock"
SSH_BASE=(-i "${KEY_PATH}" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ControlMaster=auto -o ControlPath="${CTL_SOCK}" -o ControlPersist=30m)
SSH_OPTS=("${SSH_BASE[@]}" -p "${PORT}")
SCP_OPTS=("${SSH_BASE[@]}" -P "${PORT}")

ARCHIVE=""
cleanup() {
  if [[ -S "${CTL_SOCK}" ]]; then
    ssh -S "${CTL_SOCK}" -O exit "${REMOTE}" >/dev/null 2>&1 || true
  fi
  rm -f "${CTL_SOCK}"
  if [[ -n "${ARCHIVE}" ]]; then
    rm -f "${ARCHIVE}"
  fi
}
trap cleanup EXIT

PUB_KEY="$(<"${KEY_PATH}.pub")"

echo "[1/5] Checking SSH access to ${REMOTE}:${PORT}..."
if ! ssh "${SSH_OPTS[@]}" -o BatchMode=yes "${REMOTE}" "true" 2>/dev/null; then
  echo "  -> 免密尚未授权。请在下方 password: 提示时输入云端 root 密码（输入不回显，输完按回车）；"
  echo "     输入一次后将自动写入公钥并建立复用连接，后续上传与安装无需再输密码。"
  printf '%s\n' "${PUB_KEY}" | ssh "${SSH_OPTS[@]}" "${REMOTE}" \
    "umask 077 && mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && key=\$(cat) && grep -qxF \"\$key\" ~/.ssh/authorized_keys || printf '%s\n' \"\$key\" >> ~/.ssh/authorized_keys"
fi
ssh "${SSH_OPTS[@]}" "${REMOTE}" "hostname && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && df -h / ${REMOTE_ROOT}"

echo "[2/5] Packing and uploading Sim/ from ${SIM_DIR}..."
ARCHIVE="$(mktemp /tmp/airplan_sim_sync.XXXXXX.tar.gz)"

tar -C "${SIM_DIR}" \
  --exclude="__pycache__" \
  --exclude=".pytest_cache" \
  --exclude=".mypy_cache" \
  --exclude=".ruff_cache" \
  --exclude="runs" \
  -czf "${ARCHIVE}" .

ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p '${REMOTE_ROOT}/airplan_RL/Sim'"
scp "${SCP_OPTS[@]}" "${ARCHIVE}" "${REMOTE}:${REMOTE_ROOT}/sim_sync.tar.gz"
ssh "${SSH_OPTS[@]}" "${REMOTE}" \
  "tar -xzf '${REMOTE_ROOT}/sim_sync.tar.gz' -C '${REMOTE_ROOT}/airplan_RL/Sim' && rm -f '${REMOTE_ROOT}/sim_sync.tar.gz' && chown -R root:root '${REMOTE_ROOT}/airplan_RL/Sim'"

echo "[3/5] Setting up persistent storage layout, system libs, and Python 3.12 env on cloud..."
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -s -- "${REMOTE_ROOT}" "${SKIP_VERIFY}" <<'REMOTE_EOF'
set -euo pipefail

REMOTE_ROOT="$1"
SKIP_VERIFY="$2"
SIM_REMOTE="${REMOTE_ROOT}/airplan_RL/Sim"
ENV_DIR="${REMOTE_ROOT}/envs/airplan_SIM"

if [[ -d /root/gpufree-share && -w /root/gpufree-share ]]; then
  CACHE_ROOT="/root/gpufree-share"
else
  CACHE_ROOT="${REMOTE_ROOT}"
fi

mkdir -p "${REMOTE_ROOT}/envs" "${REMOTE_ROOT}/ov_data" "${REMOTE_ROOT}/ov_cache" \
         "${CACHE_ROOT}/conda_pkgs" "${CACHE_ROOT}/pip_cache" \
         "${HOME}/.local/share" "${HOME}/.cache"

# Move any pre-existing small ov dirs before linking so symlink creation never nests.
for pair in "${HOME}/.local/share/ov:${REMOTE_ROOT}/ov_data" "${HOME}/.cache/ov:${REMOTE_ROOT}/ov_cache"; do
  link_path="${pair%%:*}"
  target_path="${pair##*:}"
  if [[ -d "${link_path}" && ! -L "${link_path}" ]]; then
    cp -a "${link_path}/." "${target_path}/" 2>/dev/null || true
    rm -rf "${link_path}"
  fi
  ln -sfn "${target_path}" "${link_path}"
done

if command -v apt-get >/dev/null 2>&1; then
  missing_pkgs=()
  for pkg in rsync libglu1-mesa libxt6 libxrender1 libxi6; do
    if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
      missing_pkgs+=("${pkg}")
    fi
  done
  if [[ ${#missing_pkgs[@]} -gt 0 ]]; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq "${missing_pkgs[@]}"
  fi
fi

CONDA_BIN=""
for candidate in /opt/conda/bin/conda /root/miniconda3/bin/conda "$(command -v conda || true)"; do
  if [[ -n "${candidate}" && -x "${candidate}" ]]; then
    CONDA_BIN="${candidate}"
    break
  fi
done
if [[ -z "${CONDA_BIN}" ]]; then
  echo "Error: conda not found on cloud host." >&2
  exit 1
fi

export CONDA_PKGS_DIRS="${CACHE_ROOT}/conda_pkgs"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip_cache"
export PIP_DEFAULT_TIMEOUT=120

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  "${CONDA_BIN}" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
  "${CONDA_BIN}" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true
  "${CONDA_BIN}" create -y -p "${ENV_DIR}" \
    --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    python=3.12
fi

echo "[4/5] Installing Isaac Sim 6.2.0.0, then Isaac Lab 3.0.0 / SB3 2.9.2 / pytest..."
"${ENV_DIR}/bin/python" -m pip install --upgrade pip
"${ENV_DIR}/bin/python" -m pip install \
  --extra-index-url https://pypi.nvidia.com \
  "isaacsim[all,extscache]==6.2.0.0" \
  "PyJWT[crypto]<3,>=2.15.1"
"${ENV_DIR}/bin/python" -m pip install \
  --extra-index-url https://pypi.nvidia.com \
  "isaaclab[sb3]==3.0.0" \
  "stable-baselines3==2.9.2" \
  "gymnasium==1.4.0" \
  "PyYAML>=6" pytest

if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
  echo "[5/5] Verifying unit tests, map alignment (RTX shader warmup), and pipeline dry-run..."
  cd "${SIM_REMOTE}"
  "${ENV_DIR}/bin/python" -m pytest -q tests/unit
  "${ENV_DIR}/bin/python" scripts/checks/verify_rmuc2027_map.py --visualizer none --device cpu
  "${ENV_DIR}/bin/python" scripts/training/run_cloud_pipeline.py \
    --python-bin "${ENV_DIR}/bin/python" \
    --n-envs 4 \
    --sim-device cpu \
    --ppo-device cuda:0 \
    --dry-run
else
  echo "[5/5] Skipping verification (--skip-verify)."
fi

echo "CLOUD_SETUP_DONE ENV=${ENV_DIR} SIM=${SIM_REMOTE}"
REMOTE_EOF

echo ""
echo "Ready! Cloud port ${PORT} is deployed and verified."
echo "Example training command on cloud:"
echo "  ssh -i ${KEY_PATH} -p ${PORT} ${REMOTE} \"cd ${REMOTE_ROOT}/airplan_RL/Sim && ${REMOTE_ROOT}/envs/airplan_SIM/bin/python scripts/training/run_cloud_pipeline.py --python-bin ${REMOTE_ROOT}/envs/airplan_SIM/bin/python --n-envs 4 --sim-device cpu --ppo-device cuda:0 --run-dir runs/cloud_v1\""
