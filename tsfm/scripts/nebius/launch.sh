#!/bin/bash
# usage: CAP_MIN=<minutes> launch.sh <tag> <queue command> <report dir> [control csv files...]
# Creates (if needed) the VM tsfm-<tag>, copies the code at HEAD (no runs / data / reports), the
# holdouts, the control csv files and the ctx2 long init checkpoints (sha256 printed on both sides),
# installs the venv, downloads GIFT-Eval, runs pytest (the queue starts only if it passes), writes
# runs/DEADLINE = creation + CAP_MIN and installs a systemd unit that resumes the queue on every boot
# (preemption) and powers off at the deadline. Queue: <queue command>, then READY_TO_PULL and a hold
# until the watcher has pulled.
set -e
t=$1; Q=$2; RD=$3; shift 3
: "${CAP_MIN:?set CAP_MIN (budget cap in minutes from VM creation)}"
H=$(cd "$(dirname "$0")" && pwd)
[ -f ~/tsfm_${t}_id ] || bash $H/create.sh $t
IP=$(cat ~/tsfm_${t}_ip)
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
for i in $(seq 1 90); do $SSH arnov@$IP true 2>/dev/null && break; sleep 5; done
L=$(cd $H/../.. && pwd)
rsync -az -e "$SSH" --exclude '.venv*' --exclude /runs/ --exclude /data/ --exclude /reports/ --exclude __pycache__ --exclude .pytest_cache $L/ arnov@$IP:tsfm/
$SSH arnov@$IP "cd tsfm; find . -name '*.sh' -not -path './.venv/*' -exec sed -i 's/\r\$//' {} +; mkdir -p data runs $RD/gift"
rsync -az -e "$SSH" $L/data/holdouts arnov@$IP:tsfm/data/
for f in "$@"; do $SSH arnov@$IP "mkdir -p tsfm/$(dirname $f)"; rsync -az -e "$SSH" $L/$f arnov@$IP:tsfm/$f; done
for s0 in 0 1; do $SSH arnov@$IP "mkdir -p tsfm/runs/r09/r09_ctx2_s${s0}_long"; rsync -az -e "$SSH" $L/runs/r09/r09_ctx2_s${s0}_long/last.pt $L/runs/r09/r09_ctx2_s${s0}_long/run.json arnov@$IP:tsfm/runs/r09/r09_ctx2_s${s0}_long/; done
$SSH arnov@$IP 'cd tsfm && sha256sum runs/r09/*/last.pt'
(cd $L && sha256sum runs/r09/r09_ctx2_s*_long/last.pt)
$SSH arnov@$IP "export SKIP_PYTEST=${SKIP_PYTEST:-0};"'set -e
sudo mkdir -p /etc/systemd/logind.conf.d
printf "[Login]\nRemoveIPC=no\n" | sudo tee /etc/systemd/logind.conf.d/10-keep-ipc.conf >/dev/null
sudo systemctl restart systemd-logind
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH; cd tsfm
uv venv -q --python 3.13 .venv && uv pip install -q -e . pytest
.venv/bin/python scripts/eval_gift.py --download > runs/download.log 2>&1 || { tail -20 runs/download.log; exit 1; }
if [ "${SKIP_PYTEST:-0}" = 1 ]; then echo "pytest skipped (run locally before launch)" > runs/pytest.log; else .venv/bin/python -m pytest tests -q -p no:cacheprovider > runs/pytest.log 2>&1 || { tail -40 runs/pytest.log; exit 1; }; fi
tail -1 runs/pytest.log; nvidia-smi --query-gpu=name --format=csv,noheader'
$SSH arnov@$IP "cd tsfm; echo $(( $(cat ~/tsfm_${t}_created) + CAP_MIN * 60 )) > runs/DEADLINE; cat runs/DEADLINE"
$SSH arnov@$IP "cd tsfm; printf '%s\n' \"$Q\" 'touch runs/READY_TO_PULL' 'for i in \$(seq 1 120); do [ -f runs/PULLED ] && break; sleep 20; done' > runs_queue.txt; cat runs_queue.txt"
$SSH arnov@$IP 'cd tsfm
cat > runs/queue.sh <<"EOF2"
#!/usr/bin/env bash
cd ~/tsfm
export PY=.venv/bin/python WORKERS=44 PATH=$HOME/.local/bin:$PATH
while read -r line; do [ -z "$line" ] && continue; echo "start $line $(date -u)" >> runs/queue.log
  bash -c "$line" < /dev/null >> runs/queue.out 2>&1; echo "end rc=$? $(date -u)" >> runs/queue.log
done < runs_queue.txt
echo "queue done $(date -u)" >> runs/queue.log
sudo shutdown -h now
EOF2
cat > runs/boot.sh <<"EOF2"
#!/usr/bin/env bash
# on every boot (first start and preemption restarts): power off at the deadline, resume the queue
cd ~/tsfm
[ -f runs/PULLED ] && { sudo shutdown -h now; exit 0; }
rem=$(( ($(cat runs/DEADLINE) - $(date +%s)) / 60 )); [ "$rem" -le 1 ] && { sudo shutdown -h now; exit 0; }
sudo shutdown -h +$rem >/dev/null 2>&1
echo "boot $(date -u)" >> runs/queue.log
nohup setsid runs/queue.sh > /dev/null 2>&1 < /dev/null &
EOF2
chmod +x runs/queue.sh runs/boot.sh
sudo tee /etc/systemd/system/tsfm-queue.service > /dev/null <<"EOF2"
[Unit]
Description=tsfm research queue (resume after preemption)
After=network-online.target
[Service]
Type=oneshot
User=arnov
ExecStart=/home/arnov/tsfm/runs/boot.sh
RemainAfterExit=yes
KillMode=process
[Install]
WantedBy=multi-user.target
EOF2
sudo systemctl daemon-reload && sudo systemctl enable --now tsfm-queue.service 2>&1 | tail -1
sleep 60; ps -eo args | grep -E "[t]rain.py" | head -1 | cut -c1-160; cat runs/queue.log'
echo LAUNCHED
