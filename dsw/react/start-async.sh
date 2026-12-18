set -euo pipefail
cd /var/tmp/dream-smoke-1211
source paths.sh
test -s logs/api-ok.json
test -s ark.key
grep -q RAY_NCCL_OK logs/check3.log
grep -q REACT_PREFLIGHT_OK logs/preflight-train.log
grep -q GRADER_PREFLIGHT_OK logs/preflight-helper.log
for i in $(seq 1 150); do
 if [ -s model_verified.json ]; then
  echo "weights verified at $(date -Is)"
  bash one.sh separate_async async01
  exit 0
 fi
 sleep 10
done
echo "weights incomplete";exit 2
