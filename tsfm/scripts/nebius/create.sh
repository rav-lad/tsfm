#!/bin/bash
# usage: create.sh <tag>  -> one preemptible L40S VM "tsfm-<tag>"; id / ip / creation time in ~/tsfm_<tag>_{id,ip,created}
# Cloud identifiers come from ~/.tsfm_nebius.env (NEBIUS_PROJECT, NEBIUS_SUBNET), kept outside the repo.
# Refuses to create a second VM (one VM at a time, always preemptible).
set -e
t=$1; : "${t:?tag}"
source ~/.tsfm_nebius.env
: "${NEBIUS_PROJECT:?}" "${NEBIUS_SUBNET:?}"
N=~/.nebius/bin/nebius
if $N compute instance list --format json | grep -q '"name"'; then
  echo "an instance already exists, refusing to create a second one:"; $N compute instance list --format json | grep '"name"'; exit 1
fi
KEY=$(cat ~/.ssh/id_ed25519.pub)
CI="#cloud-config
users:
  - name: arnov
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $KEY"
date +%s > ~/tsfm_${t}_created  # budget clock starts before the create call (conservative)
$N compute instance create \
  --parent-id "$NEBIUS_PROJECT" --name tsfm-$t \
  --resources-platform gpu-l40s-d --resources-preset 1gpu-48vcpu-288gb \
  --boot-disk-managed-disk-name tsfm-$t-disk --boot-disk-managed-disk-type network_ssd \
  --boot-disk-managed-disk-size-gibibytes 100 \
  --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
  --boot-disk-attach-mode READ_WRITE \
  --network-interfaces "[{\"name\": \"eth0\", \"ip_address\": {}, \"public_ip_address\": {}, \"subnet_id\": \"$NEBIUS_SUBNET\"}]" \
  --cloud-init-user-data "$CI" \
  --preemptible-on-preemption stop --follows-spot-price --recovery-policy fail \
  --format json > /tmp/create_$t.json 2>/tmp/create_$t.err || { tail -5 /tmp/create_$t.err; exit 1; }
python3 -c "import json; d=json.load(open('/tmp/create_$t.json')); print(d['metadata']['id'])" > ~/tsfm_${t}_id
id=$(cat ~/tsfm_${t}_id)
for i in $(seq 1 30); do
  ip=$($N compute instance get --id $id --format json | python3 -c "import sys,json; d=json.load(sys.stdin)['status']; print(d['network_interfaces'][0]['public_ip_address']['address'].split('/')[0])" 2>/dev/null) && [ -n "$ip" ] && break
  sleep 10
done
echo "$ip" > ~/tsfm_${t}_ip
echo "$t $id $ip"
