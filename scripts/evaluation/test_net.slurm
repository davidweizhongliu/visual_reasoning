#!/bin/bash
# Does a compute node have outbound HTTPS?
#
# This decides whether the API-based agent sweeps (Codex/Astra, Claude Code,
# DeepSeek Harness) can run as SLURM jobs instead of on the shared login node.
# Those workloads never touch a GPU -- inference happens on the provider's
# servers and local work is just ffmpeg plus network waiting -- so this asks for
# CPUs only, which also queues faster.
#
#   sbatch test_net.slurm
#
# NOT the pli partition: it rejects jobs that do not allocate a GPU
# ("You are requesting the PLI nodes but not allocating GPUs! Rejecting job"),
# and these API workloads never use one. The cpu partition under the karthikn
# account is the correct home for them.
#SBATCH --job-name=net-test
#SBATCH --account=karthikn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:03:00
#SBATCH --output=logs/net-test-%j.out
#SBATCH --error=logs/net-test-%j.err

echo "host:   $(hostname)"
echo "job:    $SLURM_JOB_ID"
echo "date:   $(date)"
echo

echo "=== proxy environment (clusters often require one) ==="
env | grep -iE "^(http|https|ftp|no)_proxy|^(HTTP|HTTPS|FTP|NO)_PROXY" || echo "  (none set)"
echo

echo "=== DNS resolution ==="
for host in api.openai.com api.anthropic.com api.deepseek.com registry.npmjs.org; do
  if getent hosts "$host" >/dev/null 2>&1; then
    echo "  OK      $host -> $(getent hosts "$host" | head -1 | awk '{print $1}')"
  else
    echo "  FAIL    $host (no DNS)"
  fi
done
echo

echo "=== HTTPS reachability (401/404 = reached the server, which is success) ==="
for url in \
  https://api.openai.com/v1/models \
  https://api.anthropic.com/v1/models \
  https://api.deepseek.com/v1/models \
  https://registry.npmjs.org/ ; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$url" 2>/dev/null)
  if [ "$code" = "000" ]; then
    echo "  BLOCKED $url"
  else
    echo "  HTTP $code  $url"
  fi
done
echo

echo "=== authenticated round trip (real call, ~free) ==="
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  code=$(curl -s -o /tmp/net_test_body.$$ -w '%{http_code}' --max-time 20 \
    https://api.anthropic.com/v1/models/claude-haiku-4-5 \
    -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01")
  echo "  anthropic models endpoint: HTTP $code"
  [ "$code" = "200" ] && head -c 120 /tmp/net_test_body.$$ && echo
  rm -f /tmp/net_test_body.$$
else
  echo "  ANTHROPIC_API_KEY not exported into the job environment"
fi
echo

echo "=== does the CLI itself work here? ==="
export PATH="$HOME/.local/bin:$PATH"
command -v codex >/dev/null && echo "  codex on PATH: $(codex --version 2>&1 | head -1)" \
                            || echo "  codex NOT on PATH"
command -v claude >/dev/null && echo "  claude on PATH: $(claude --version 2>&1 | head -1)" \
                             || echo "  claude NOT on PATH"
echo
echo "cpus: $(nproc)   mem: $(free -g | awk '/^Mem:/{print $2"G"}')"
echo "end: $(date)"
