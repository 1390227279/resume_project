#!/usr/bin/env bash
# Canonical production entry point; see self/完整系统接入契约.md on Windows.
set -Eeuo pipefail
exec bash "$(dirname "$0")/start_integrated.sh" "$@"
