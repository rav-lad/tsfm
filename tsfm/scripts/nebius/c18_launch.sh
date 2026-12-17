#!/bin/bash
# usage: CAP_MIN=<minutes> c16_launch.sh <tag>
# Cycle 18 on one preemptible L40S, built to run with the user's PC switched off:
# creates the VM (create.sh: refuses a second one), copies the working tree (no runs / data / reports),
# probe_tsfm_b.py (to ~, the scripts' ROOT.parent), the two B checkpoints and the CPU reference CSVs
# (sha256 printed on both sides), installs the venv, downloads GIFT-Eval, runs the benchmark tests,
# then runs scripts/c18_vm_queue.sh under a systemd unit that resumes it after a preemption.
# At the end of the queue: runs/C18_DONE, then power off. A later boot with C18_DONE stays up (to pull),
# without restarting the queue. Before C18_DONE every boot powers off at creation + CAP_MIN.
set -e
t=$1; : "${t:?tag}" "${CAP_MIN:?set CAP_MIN (minutes from VM creation)}"
H=$(cd "$(dirname "$0")" && pwd)
[ -f ~/tsfm_${t}_id ] || bash $H/create.sh $t
IP=$(cat ~/tsfm_${t}_ip)
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
for i in $(seq 1 90); do $SSH arnov@$IP true 2>/dev/null && break; sleep 5; done
L=$(cd $H/../.. && pwd)
rsync -az -e "$SSH" --exclude '.venv*' --exclude /runs/ --exclude /data/ --exclude /reports/ --exclude __pycache__ --exclude .pytest_cache $L/ arnov@$IP:tsfm/
rsync -az -e "$SSH" $L/../probe_tsfm_b.py $L/../cycle17.py $L/../cycle18.py arnov@$IP:
$SSH arnov@$IP "cd tsfm; find . -name '*.sh' -not -path './.venv/*' -exec sed -i 's/\r\$//' {} +; mkdir -p data runs/c11/c11_B_s0 runs/c11/c11_B_s1 reports/research/16_diagnostic/gift reports/research/16_diagnostic/probe"
for s in 0 1; do rsync -az -e "$SSH" $L/runs/c11/c11_B_s$s/last.pt arnov@$IP:tsfm/runs/c11/c11_B_s$s/; done
rsync -az -e "$SSH" $L/reports/research/16_diagnostic/gift/c16_B0_devclean.csv $L/reports/research/16_diagnostic/gift/c16_B1_devclean.csv arnov@$IP:tsfm/reports/research/16_diagnostic/gift/
rsync -az -e "$SSH" $L/reports/research/16_diagnostic/probe/probe_B0.csv $L/reports/research/16_diagnostic/probe/probe_B1.csv arnov@$IP:tsfm/reports/research/16_diagnostic/probe/
$SSH arnov@$IP 'cd tsfm && sha256sum runs/c11/*/last.pt reports/research/16_diagnostic/gift/*.csv ~/probe_tsfm_b.py ~/cycle17.py ~/cycle18.py'
(cd $L && sha256sum runs/c11/c11_B_s*/last.pt reports/research/16_diagnostic/gift/c16_B[01]_devclean.csv ../probe_tsfm_b.py ../cycle17.py ../cycle18.py)
$SSH arnov@$IP 'set -e
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH; cd tsfm
{ [ -d .venv ] || uv venv -q --python 3.13 .venv; } && uv pip install -q -e . pytest
.venv/bin/python scripts/eval_gift.py --download > runs/download.log 2>&1 || { tail -20 runs/download.log; exit 1; }
.venv/bin/python -m pytest tests/benchmarks -q -p no:cacheprovider > runs/pytest.log 2>&1 || { tail -40 runs/pytest.log; exit 1; }
tail -1 runs/pytest.log; nvidia-smi --query-gpu=name --format=csv,noheader'
$SSH arnov@$IP "cd tsfm; echo $(( $(cat ~/tsfm_${t}_created) + CAP_MIN * 60 )) > runs/DEADLINE; cat runs/DEADLINE"
$SSH arnov@$IP 'cd tsfm
cat > runs/queue.sh <<"EOF2"
#!/usr/bin/env bash
cd ~/tsfm
export PATH=$HOME/.local/bin:$PATH
echo "start $(date -u)" >> runs/queue.log
bash scripts/c18_vm_queue.sh < /dev/null >> runs/queue.out 2>&1; echo "end rc=$? $(date -u)" >> runs/queue.log
touch runs/C18_DONE
sudo shutdown -h now
EOF2
cat > runs/boot.sh <<"EOF2"
#!/usr/bin/env bash
# every boot: after C18_DONE stay up for the pull; otherwise power off at the deadline and resume the queue
cd ~/tsfm
[ -f runs/C18_DONE ] && { echo "boot after done $(date -u)" >> runs/queue.log; exit 0; }
rem=$(( ($(cat runs/DEADLINE) - $(date +%s)) / 60 )); [ "$rem" -le 1 ] && { sudo shutdown -h now; exit 0; }
sudo shutdown -h +$rem >/dev/null 2>&1
echo "boot $(date -u)" >> runs/queue.log
nohup setsid runs/queue.sh > /dev/null 2>&1 < /dev/null &
EOF2
chmod +x runs/queue.sh runs/boot.sh
sudo tee /etc/systemd/system/tsfm-queue.service > /dev/null <<"EOF2"
[Unit]
Description=tsfm cycle 18 queue (resume after preemption)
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
sleep 90; cat runs/queue.log; tail -3 reports/research/18_past_weight/vm_queue.log'
echo LAUNCHED
