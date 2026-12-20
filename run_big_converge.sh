#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 新的大符开火策略：弹道解算成功且残差窗口门限通过后才允许开火。
export POWER_RUNE_BIG_FIRE_STRATEGY="${POWER_RUNE_BIG_FIRE_STRATEGY:-tracking_error_decrease}"

exec "${ROOT}/run.sh" "$@"
