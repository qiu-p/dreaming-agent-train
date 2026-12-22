#!/usr/bin/env bash
# Run one explicit stage only. Credit assignment is never exported to evaluation.
set -euo pipefail
source dsw/pi/paths.sh
exec 9>.pi-run.lock
flock -n 9
start_credit() {
    [[ -n "$recipe" ]] || return 0
    export PI_CA_DIR="$N/$1"
    mkdir "$PI_CA_DIR"
    cp "dsw/pi/$mode/$recipe" "$PI_CA_DIR/"
}
train() {
    bash dsw/launch.sh "$C/$1.yaml" >"$1.log" 2>&1
    python dsw/pi/audit.py "$1"
}
case "${1:-}" in
    smoke)
        test ! -e runs/librarian/pi-smoke
        test ! -e .pi-accepted
        start_credit smoke-ca
        train pi-smoke
        if [[ -n "$recipe" ]]; then
            python "dsw/pi/$mode/verify_$mode.py"
            python dsw/pi/segment_audit.py
        fi
        cp .pi-mode .pi-accepted
        ;;
    formal)
        cmp .pi-mode .pi-accepted
        python dsw/pi/audit.py pi-smoke
        test ! -e runs/librarian/pi-30 && test ! -e runs/librarian/pi-60 || exit 1
        if [[ -n "$recipe" ]]; then
            cmp "dsw/pi/$mode/$recipe" "smoke-ca/$recipe"
        fi
        if [[ -n "${PI_ARCHIVE:-}" ]]; then
            mkdir "$PI_ARCHIVE"
            trap 'echo $? >formal.exit' EXIT
            python dsw/pi/backup.py 9>&- >backup.log 2>&1 &
            archive=$!
        fi
        start_credit formal-ca
        train pi-30
        train pi-60
        if [[ -n "${PI_ARCHIVE:-}" ]]; then wait "$archive"; fi
        ;;
    evaluate)
        python dsw/pi/audit.py pi-30
        python dsw/pi/audit.py pi-60
        bash dsw/pi/eval.sh
        ;;
    *) echo "Usage: bash dsw/pi/run.sh smoke|formal|evaluate" >&2; exit 2 ;;
esac
