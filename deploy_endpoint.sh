#!/usr/bin/env bash
# Inference Endpoint for the fine-tuned model: vLLM on one L4, scales to zero after 15 idle minutes.
# A cold start takes a few minutes; until it is up the agent times out after HF_TIMEOUT_S and uses its rules.
# Instance names (nvidia-l4, x1) are from memory of the HF docs and unchecked: confirm them on the endpoint creation
# page (or `hf endpoints catalog list`) before the first run. A replica costs money while it is up.
set -euo pipefail
hf endpoints deploy netops-qwen3-8b \
  --repo Puffinism/netops-qwen3-8b --framework vllm --task text-generation \
  --vendor aws --region us-east-1 --accelerator gpu --instance-type nvidia-l4 --instance-size x1 \
  --min-replica 0 --max-replica 1 --scale-to-zero-timeout 15
echo "Put the endpoint URL in .env as HF_ENDPOINT_URL and your token as HF_TOKEN."
echo "Pause it between demos: hf endpoints pause netops-qwen3-8b"
