#!/bin/bash
# One-time: Docker Engine + NVIDIA Container Toolkit inside WSL Ubuntu, so the release image can be built and run on the
# laptop GPU. Run it yourself (needs your sudo password):   sudo bash scripts/install_docker_wsl.sh
# Uses Ubuntu's own docker.io package and NVIDIA's generic apt repository for the toolkit.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
USER_NAME=${SUDO_USER:?run with sudo from your normal user}

apt-get update
apt-get install -y docker.io docker-buildx curl gnupg ca-certificates

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update
apt-get install -y nvidia-container-toolkit

nvidia-ctk runtime configure --runtime=docker
usermod -aG docker "$USER_NAME"
if pidof systemd >/dev/null; then systemctl enable --now docker; systemctl restart docker; else service docker restart; fi

docker run --rm --gpus all nvidia/cuda:13.2.0-base-ubuntu24.04 nvidia-smi --query-gpu=name --format=csv,noheader \
  && echo "OK: Docker sees the GPU. Open a new WSL terminal (or run 'newgrp docker') so '$USER_NAME' can use docker without sudo."
