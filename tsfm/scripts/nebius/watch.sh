#!/bin/bash
# usage: CAP_MIN=<minutes> CUT_MIN=<minutes> watch.sh <tag> <runs subdir> <report dir>
# Restarts the VM after a preemption, pulls when the queue is done (READY_TO_PULL) or at CUT_MIN after
# creation (budget guard: stops the queue and pulls whatever exists), verifies sha256 of the
# checkpoints (or of the files named HASH_NAME, e.g. "*.csv"), then deletes the VM and checks that no instance / disk is left.
: "${CAP_MIN:?}" "${CUT_MIN:?}"
t=$1; RS=$2; R=$3
NEB=~/.nebius/bin/nebius
ID=$(cat ~/tsfm_${t}_id); T0=$(cat ~/tsfm_${t}_created)
LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
LOG=$LOCAL/$R/vm_logs/watch_$t.log; mkdir -p "$(dirname $LOG)"
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
log() { echo "$(date -u '+%F %T') [+$(( ($(date +%s) - T0) / 60 )) min] $*" >> "$LOG"; }
ip() { $NEB compute instance get --id $ID --format json | python3 -c 'import json,sys;d=json.load(sys.stdin)
for n in d["status"].get("network_interfaces",[]):
  a=n.get("public_ip_address",{}).get("address")
  if a: print(a.split("/")[0])'; }
state() { $NEB compute instance get --id $ID --format json | python3 -c 'import json,sys;print(json.load(sys.stdin)["status"]["state"])'; }
pull() {
  $SSH arnov@$IP "cd tsfm; find $RS -name '${HASH_NAME:-last.pt}' -print0 | sort -z | xargs -0 -r sha256sum > $RS/sha256_vm.txt"
  mkdir -p "$LOCAL/$RS" "$LOCAL/$R/gift" "$LOCAL/$R/vm_logs"
  rsync -a -e "$SSH" arnov@$IP:tsfm/$RS/ "$LOCAL/$RS/" 2>>"$LOG"
  rsync -a -e "$SSH" arnov@$IP:tsfm/$R/gift/ "$LOCAL/$R/gift/" 2>>"$LOG"
  for f in queue.log queue.out pytest.log download.log; do rsync -a -e "$SSH" arnov@$IP:tsfm/runs/$f "$LOCAL/$R/vm_logs/$t-$f" 2>>"$LOG"; done
  (cd "$LOCAL" && sha256sum -c --quiet $RS/sha256_vm.txt >>"$LOG" 2>&1)
}
finish() {
  $NEB compute instance delete --id $ID >>"$LOG" 2>&1 && log "VM deleted" || log "delete FAILED"
  log "instances: $($NEB compute instance list --format json | grep -c '"id": "computeinstance') disks: $($NEB compute disk list --format json | grep -c '"id": "computedisk')"
  log "PULL_DONE"; exit 0
}
log "watcher start (cap $CAP_MIN, cut $CUT_MIN min from creation)"
while true; do
  EL=$(( ($(date +%s) - T0) / 60 ))
  S=$(state 2>>"$LOG") || { log "nebius get failed (token expired?)"; sleep 60; continue; }
  if [ "$S" = STOPPED ]; then log "VM STOPPED -> start"; $NEB compute instance start --id $ID >/dev/null 2>>"$LOG"; sleep 60; continue; fi
  [ "$S" = RUNNING ] || { log "state $S"; sleep 20; continue; }
  IP=$(ip)
  ST=$($SSH arnov@$IP 'cd tsfm; tail -1 runs/queue.log | cut -c1-110; ls runs/READY_TO_PULL 2>/dev/null; true' 2>>"$LOG") || { sleep 20; continue; }
  log "$(echo "$ST" | head -1)"
  CUT=0; [ $EL -ge $CUT_MIN ] && CUT=1
  if echo "$ST" | grep -q READY_TO_PULL || [ $CUT = 1 ]; then
    [ $CUT = 1 ] && { log "BUDGET CUT -> stopping the queue, pulling what exists"; $SSH arnov@$IP 'sudo systemctl disable tsfm-queue.service; ps -eo pid,args | grep -E "[q]ueue.sh|[t]rain.py|[e]val_gift.py" | awk "{print \$1}" | xargs -r kill' 2>>"$LOG"; sleep 10; }
    log "pulling"
    if pull; then log "hashes OK"; $SSH arnov@$IP 'touch tsfm/runs/PULLED'; sleep 5; finish
    else log "HASH MISMATCH / pull error, retrying in 30 s"; sleep 30; continue; fi
  fi
  sleep 30
done
