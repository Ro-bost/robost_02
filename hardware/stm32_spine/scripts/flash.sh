#!/usr/bin/env bash
# Writes the bridge firmware into Nucleo boards over their ST-LINK USB port.
#
#   flash.sh spine.bin          the only connected board (or STLINK_SERIAL=<serial>)
#   flash.sh --all spine.bin    every connected board, one after the other
#   flash.sh --list             serial numbers of the connected boards
#
# Uses st-flash (apt: stlink-tools); falls back to OpenOCD when st-flash is missing.
set -euo pipefail

serials() {
  st-info --probe 2>/dev/null | awk '/serial:/ {print $2}'
}

flash_one() {  # <bin> [serial]
  local bin=$1 serial=${2:-}
  if command -v st-flash >/dev/null; then
    if [[ -n $serial ]]; then
      st-flash --serial "$serial" --reset write "$bin" 0x08000000
    else
      st-flash --reset write "$bin" 0x08000000
    fi
  elif command -v openocd >/dev/null; then
    local select=()
    [[ -n $serial ]] && select=(-c "adapter serial $serial")
    openocd -f interface/stlink.cfg "${select[@]}" -f target/stm32f4x.cfg \
      -c "program $bin 0x08000000 verify reset exit"
  else
    echo "Neither st-flash nor openocd found: sudo apt install stlink-tools" >&2
    exit 1
  fi
}

case ${1:-} in
  --list)
    command -v st-info >/dev/null || { echo "st-info missing: sudo apt install stlink-tools" >&2; exit 1; }
    serials
    ;;
  --all)
    bin=${2:?usage: flash.sh --all spine.bin}
    command -v st-info >/dev/null || { echo "st-info missing: sudo apt install stlink-tools" >&2; exit 1; }
    mapfile -t all < <(serials)
    [[ ${#all[@]} -gt 0 ]] || { echo "No ST-LINK found (USB cable? permissions: udev rules of stlink-tools)" >&2; exit 1; }
    for s in "${all[@]}"; do
      echo "== board with ST-LINK $s"
      flash_one "$bin" "$s"
    done
    ;;
  ""|-h|--help)
    sed -n '2,9p' "$0"
    ;;
  *)
    flash_one "$1" "${STLINK_SERIAL:-}"
    ;;
esac
