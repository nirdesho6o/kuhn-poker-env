#!/usr/bin/env bash
# Writes the Hugging Face dataset page: WRITEUP.md with the metadata header Hugging Face needs.
#   bash scripts/build_hf_card.sh /tmp/hf_card.md
set -euo pipefail
cd "$(dirname "$0")/.."
{
  cat <<'YAML'
---
license: mit
pretty_name: Kuhn poker, fictitious play vs self-play
tags: [reinforcement-learning, game-theory, poker, self-play, grpo]
viewer: false
---

YAML
  cat WRITEUP.md
} > "$1"
echo "wrote $1"
