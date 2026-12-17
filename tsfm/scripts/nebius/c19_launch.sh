#!/bin/bash
# usage: CAP_MIN=<minutes from now> c19_launch.sh <tag of the existing STOPPED VM, e.g. c18>
# Cycle 19 on the existing preemptible L40S (never creates nor deletes a VM): starts it, copies the working
# tree (no runs / data / reports), cycle19.py, the seed-0 shift weights and the reference CSVs (sha256 on both
# sides), re-arms runs/queue.sh + runs/boot.sh for scripts/c19_vm_queue.sh (the systemd unit from the earlier
# launch already runs runs/boot.sh at every boot), then starts the queue. At the end: runs/C19_DONE and power off.
set -e
t=$1; : "${t:?tag}" "${CAP_MIN:?set CAP_MIN}"
N=~/.nebius/bin/nebius
id=$(cat ~/tsfm_${t}_id)
H=$(cd "$(dirname "$0")" && pwd)
L=$(cd $H/../.. && pwd)
state=$($N compute instance get --id $id --format json | python3 -c "import sys,json; print(json.load(sys.stdin)['status']['state'])")
echo "state before: $state"
[ "$state" = RUNNING ] || $N compute instance start --id $id > /dev/null
for i in $(seq 1 40); do
  ip=$($N compute instance get --id $id --format json | python3 -c "import sys,json; d=json.load(sys.stdin)['status']; print(d['network_interfaces'][0]['public_ip_address']['address'].split('/')[0])" 2>/dev/null) && [ -n "$ip" ] && break
  sleep 10
done
[ -n "$ip" ] || { echo "no IP"; exit 1; }
echo "$ip" > ~/tsfm_${t}_ip
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
for i in $(seq 1 60); do $SSH arnov@$ip true 2>/dev/null && break; sleep 5; done
rsync -az -e "$SSH" --exclude '.venv*' --exclude /runs/ --exclude /data/ --exclude /reports/ --exclude __pycache__ --exclude .pytest_cache $L/ arnov@$ip:tsfm/
rsync -az -e "$SSH" $L/../probe_tsfm_b.py $L/../cycle19.py arnov@$ip:
$SSH arnov@$ip "cd tsfm; find . -name '*.sh' -not -path './.venv/*' -exec sed -i 's/\r\$//' {} +; mkdir -p runs/c19 reports/research/16_diagnostic/gift reports/research/16_diagnostic/probe"
rsync -az -e "$SSH" $L/runs/c19/theta_B0.npz arnov@$ip:tsfm/runs/c19/
rsync -az -e "$SSH" $L/reports/research/16_diagnostic/gift/c16_B0_devclean.csv $L/reports/research/16_diagnostic/gift/c16_B1_devclean.csv arnov@$ip:tsfm/reports/research/16_diagnostic/gift/
rsync -az -e "$SSH" $L/reports/research/16_diagnostic/probe/probe_B0.csv $L/reports/research/16_diagnostic/probe/probe_B1.csv arnov@$ip:tsfm/reports/research/16_diagnostic/probe/
$SSH arnov@$ip 'cd tsfm && sha256sum runs/c19/theta_B0.npz runs/c11/*/last.pt reports/research/16_diagnostic/gift/c16_B[01]_devclean.csv ~/probe_tsfm_b.py ~/cycle19.py; ls runs/c16/preds/'
(cd $L && sha256sum runs/c19/theta_B0.npz runs/c11/c11_B_s*/last.pt reports/research/16_diagnostic/gift/c16_B[01]_devclean.csv ../probe_tsfm_b.py ../cycle19.py)
$SSH arnov@$ip ".venv/bin/python -c 1 2>/dev/null; cd tsfm && .venv/bin/python ~/cycle19.py && nvidia-smi --query-gpu=name --format=csv,noheader; echo \$(( \$(date +%s) + $CAP_MIN * 60 )) > runs/DEADLINE"
$SSH arnov@$ip 'cd tsfm
cat > runs/queue.sh <<"EOF2"
#!/usr/bin/env bash
cd ~/tsfm
export PATH=$HOME/.local/bin:$PATH
echo "start c19 $(date -u)" >> runs/queue.log
bash scripts/c19_vm_queue.sh < /dev/null >> runs/queue.out 2>&1; echo "end c19 rc=$? $(date -u)" >> runs/queue.log
touch runs/C19_DONE
sudo shutdown -h now
EOF2
cat > runs/boot.sh <<"EOF2"
#!/usr/bin/env bash
# every boot: after C19_DONE stay up for the pull; otherwise power off at the deadline and resume the queue
cd ~/tsfm
[ -f runs/C19_DONE ] && { echo "boot after c19 done $(date -u)" >> runs/queue.log; exit 0; }
rem=$(( ($(cat runs/DEADLINE) - $(date +%s)) / 60 )); [ "$rem" -le 1 ] && { sudo shutdown -h now; exit 0; }
sudo shutdown -h +$rem >/dev/null 2>&1
echo "boot c19 $(date -u)" >> runs/queue.log
nohup setsid runs/queue.sh > /dev/null 2>&1 < /dev/null &
EOF2
chmod +x runs/queue.sh runs/boot.sh
systemctl is-enabled tsfm-queue.service
bash runs/boot.sh; sleep 60; tail -3 runs/queue.log; tail -3 reports/research/19_median_readout/vm_queue.log'
echo LAUNCHED
