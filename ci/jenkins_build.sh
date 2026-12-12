#!/bin/bash
# Jenkins Freestyle -> Build -> Execute shell
# Bindings: KAGGLE_JSON (secret file = kaggle-json), DH_USER + DH_TOKEN (dockerhub)
set -euo pipefail
export KAGGLE_USERNAME=$(python3 -c "import json,os; print(json.load(open(os.environ['KAGGLE_JSON']))['username'])")
export KAGGLE_KEY=$(python3 -c "import json,os; print(json.load(open(os.environ['KAGGLE_JSON']))['key'])")
export PATH=/opt/kaggle-venv/bin:$PATH

BATCH_DS="fa23-bcs-129-batches"
CKPT_DS="fa23-bcs-129-ckpt"
KERNEL="fa23-bcs-129-train"
IMAGE="dua9875/fa23-bcs-129-food101"
PORT=8000
export APP_URL="http://localhost:${PORT}"
KUSER="$KAGGLE_USERNAME"
TIMEOUT=2400          # 40 minutes for the Kaggle run

wait_dataset_ready() {            # $1 = owner/slug
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 || true); echo "dataset $1: $s"
    echo "$s" | grep -qi '^ready' && return 0
    sleep 10
  done
  echo "dataset $1 never became ready"; return 1
}

# ---- (1) find the batch file added/changed by the latest commit ----------------
if ! git rev-parse HEAD~1 >/dev/null 2>&1; then echo "single commit, no batch"; exit 0; fi
CHANGED=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' || true)
if [ -z "$CHANGED" ]; then echo "No batch file in this commit - nothing to do."; exit 0; fi
BATCH_FILE=$(echo "$CHANGED" | tail -n1)
export BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "Batch file: $BATCH_FILE ($BATCH_NAME), rows: $(($(wc -l < "$BATCH_FILE")-1))"

rm -rf stage_batch && mkdir stage_batch
cp "$BATCH_FILE" stage_batch/
cat > stage_batch/dataset-metadata.json <<META_EOF
{"title": "$BATCH_DS", "id": "$KUSER/$BATCH_DS", "licenses": [{"name": "CC0-1.0"}]}
META_EOF
kaggle datasets version -p stage_batch -m "$BATCH_NAME build $BUILD_NUMBER"
wait_dataset_ready "$KUSER/$BATCH_DS"

# ---- (2) start retraining on Kaggle (T4 x2) --------------------------------------
git checkout -- kaggle/
sed -i "s/KAGGLE_USER/$KUSER/g" kaggle/kernel-metadata.json
sed -i "s/__BUILD__/$BUILD_NUMBER/" kaggle/train.py
ACC=""
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  ACC="--accelerator ${ACCELERATOR:-NvidiaTeslaT4}"    # check: kaggle kernels push --help
fi
echo "push flags: $ACC"
kaggle kernels push -p kaggle/ $ACC
sleep 60

# ---- (3) poll until finished (40 min timeout) ----------------------------------
START=$(date +%s)
while true; do
  ST=$(kaggle kernels status "$KUSER/$KERNEL" 2>&1 || true)
  echo "[$(date +%T)] $ST"
  if echo "$ST" | grep -qiE 'error|fail|cancel'; then echo "Kaggle run failed"; exit 1; fi
  if echo "$ST" | grep -qi 'complete'; then
    # ---- (4) download output; make sure it belongs to THIS build ------------------
    rm -rf out && mkdir out
    kaggle kernels output "$KUSER/$KERNEL" -p out
    if [ -f out/run_info.json ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('out/run_info.json'))['build']=='$BUILD_NUMBER' else 1)"; then
      break
    fi
    echo "output is from an older run, waiting..."
  fi
  if [ $(( $(date +%s) - START )) -gt $TIMEOUT ]; then echo "Timeout after 40 minutes"; exit 1; fi
  sleep 30
done
ls -l out
grep -i "GPUs:" out/*.log 2>/dev/null | head -3 || true

# ---- (5) gate ----------------------------------------------------------------------
NEW_ACC=$(python3 -c "import json; print(json.load(open('out/metrics.json'))['accuracy'])")
OLD_ACC=$(curl -s -m 10 "$APP_URL/accuracy" | python3 -c "import sys,json; print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
OLD_ACC=${OLD_ACC:-0}
echo "new accuracy: $NEW_ACC   running app accuracy: $OLD_ACC"

if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$NEW_ACC" "$OLD_ACC"; then
  # keep gpus + train_minutes from the first training run (taken from the live app)
  python3 - <<'PY_EOF'
import json, os, urllib.request
new = json.load(open("out/metrics.json"))
try:
    live = json.load(urllib.request.urlopen(os.environ["APP_URL"] + "/accuracy", timeout=10))
    new["gpus"], new["train_minutes"] = live["gpus"], live["train_minutes"]
except Exception:
    pass
new["model_version"] = "build-" + os.environ["BUILD_NUMBER"]
new["trained_on_batch"] = os.environ["BATCH_NAME"]
new["student_id"] = "FA23-BCS-129"
json.dump(new, open("out/metrics.json", "w"))
print(new)
PY_EOF

  # upload new checkpoint (model.pt + metrics.json) as a new version
  rm -rf stage_ckpt && mkdir stage_ckpt
  cp out/model.pt out/metrics.json stage_ckpt/
  cat > stage_ckpt/dataset-metadata.json <<META_EOF
{"title": "$CKPT_DS", "id": "$KUSER/$CKPT_DS", "licenses": [{"name": "CC0-1.0"}]}
META_EOF
  kaggle datasets version -p stage_ckpt -m "build $BUILD_NUMBER $BATCH_NAME"
  wait_dataset_ready "$KUSER/$CKPT_DS"

  # docker build + push + replace container
  rm -rf ctx && mkdir ctx
  cp -r app Dockerfile ctx/
  cp out/model.pt out/metrics.json out/classes.json ctx/
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" ctx
  echo "$DH_TOKEN" | docker login -u "$DH_USER" --password-stdin
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker logout
  docker rm -f food || true
  docker run -d --name food --restart always -p ${PORT}:8000 "$IMAGE:build-$BUILD_NUMBER"
  docker image prune -f || true
  echo "model deployed"
else
  echo "model rejected"
fi
exit 0