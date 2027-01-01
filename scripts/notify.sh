#!/usr/bin/env bash
# Push notifications through ntfy.sh. Does nothing unless NTFY_TOPIC is set.
#
#   notify.sh ready  <name> <port>      wait until ComfyUI answers, then say so
#   notify.sh failed <name> <message>   say what went wrong, once per pod
#
# Runs next to ComfyUI and never stops it: every problem in here is ignored.
# The same file is used in the fluxklein9b and minimax-h3-template repos.

[ -n "${NTFY_TOPIC:-}" ] || exit 0

SERVER="${NTFY_SERVER:-https://ntfy.sh}"
MARKER="${NTFY_MARKER:-/tmp/.ntfy-failed}"
LIMIT="${NTFY_WAIT_SECONDS:-900}"

send() {  # title, message, priority, tag, link
    curl -fsS -m 15 --retry 3 -o /dev/null \
        -H "Title: $1" -H "Priority: $3" -H "Tags: $4" ${5:+-H "Click: $5"} \
        -d "$2" "$SERVER/$NTFY_TOPIC" 2>/dev/null \
        && echo "[notify] sent: $1" || echo "[notify] could not reach $SERVER"
}

failed() {  # name, message. A crashing container restarts again and again.
    [ -e "$MARKER" ] && return
    : > "$MARKER"
    send "$1: problem on your pod" "$2 The pod is still running and costing money." high warning
}

name="$2"
case "$1" in
    failed)
        failed "$name" "$3"
        ;;
    ready)
        port="$3"
        link=""
        [ -n "${RUNPOD_POD_ID:-}" ] && link="https://${RUNPOD_POD_ID}-${port}.proxy.runpod.net"
        while ! curl -fs -m 5 -o /dev/null "http://127.0.0.1:${port}/system_stats"; do
            if [ "$SECONDS" -ge "$LIMIT" ]; then
                failed "$name" "ComfyUI did not start within $((LIMIT / 60)) minutes. Check the pod's log."
                exit 0
            fi
            sleep 2
        done
        if [ -e "$MARKER" ]; then
            # Reported as failed before: models missing, or an earlier try crashed.
            send "$name is up" "ComfyUI started after the problem reported earlier. Tap to open it; check that your models are there." high warning "$link"
        else
            send "$name is ready" "ComfyUI is up. Tap to open it." high rocket "$link"
        fi
        ;;
esac
exit 0
