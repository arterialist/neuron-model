#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNAME_S="$(uname -s)"

case "${UNAME_S}" in
  Darwin*) OUT="${DIR}/libpaula_spiking.dylib" ;;
  Linux*)  OUT="${DIR}/libpaula_spiking.so" ;;
  *)       OUT="${DIR}/paula_spiking.dll" ;;
esac

echo "Building ${OUT} ..."
rustc -O --crate-type cdylib "${DIR}/paula_spiking_kernel.rs" -o "${OUT}"
echo "Built ${OUT}"
