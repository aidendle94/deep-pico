#!/usr/bin/env bash
# Start only on rank 0. The files under ~/dsgb10/deep-pico-1214 are private to each machine.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src="$here/build/src"
state="$HOME/dsgb10/deep-pico-1214"
export FLEET="${FLEET:-$state/fleet.conf}"
export DSGB10_HOME="$state/concurrent-service"
export DSGB10_BIN="$here/build/engine/server/dsgb10_rank"
export DSGB10_FRONT_BIN="$src/frontend/target/release/dsfront"
export DSGB10_ADDR=127.0.0.1 DSGB10_PORT="${PICO_PORT:-8210}"
export DSGB10_KEY_FILE="$state/api-key"
tokenizer="$state/tokenizer.json"
head_hash=c1f8f9e87741da59ca911a5051447740c2a0d59c756d154e79fffa3fc40484bd
tokenizer_hash=c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b
service="$src/engine/server/service.sh"

fail() { printf '%s\n' "$*" >&2; exit 1; }
verify_file() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status || fail "Check failed for $2"; }

case "${1:-}" in
    stop|status) exec "$service" "$1" ;;
    prepare|check|start|profile) ;;
    *) fail 'Usage: serve.sh {profile|prepare|check|start|status|stop}' ;;
esac

[[ "$state" != *[[:space:]]* ]] || fail 'The Pico service requires a home path without whitespace'
[[ $DSGB10_PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( DSGB10_PORT <= 65535 )) || fail 'Invalid PICO_PORT'
shared=${PICO_SHARED_PREFIX:-1}
[[ "$shared" == 0 || "$shared" == 1 ]] || fail 'PICO_SHARED_PREFIX must be 0 or 1'
export DSGB10_IMAGE_PREFIX="$shared"
export DSGB10_FRONT_ARGS="--max-tokens 262144 --tokenizer $tokenizer --encoding 1017 --model-name deepseek-v4.1-flash --thinking --prediction"
if [[ -n ${PICO_VISION_ADDR:-} ]]; then
    [[ $PICO_VISION_ADDR =~ ^127\.0\.0\.1:([1-9][0-9]{0,4})$ ]] && (( BASH_REMATCH[1] <= 65535 )) ||
        fail 'PICO_VISION_ADDR must point to a local encoder at 127.0.0.1:PORT'
    DSGB10_FRONT_ARGS+=" --vision-addr $PICO_VISION_ADDR --max-image-rows 110000 --max-image-rows-in-flight 550000"
fi

# Keep the four-rank DCP profile separate from the original 16-slot service.
disk=${PICO_SPILL_GIB:-32}
[[ "$disk" =~ ^[0-9]+$ ]] || fail 'PICO_SPILL_GIB must be an integer'

settings=(
    OVERLAP_SMALL=1 MOE_PLAN=1 PREFIX_GRAPH=1 TRIM_ATTN=1 FUSE_ACCEPT=1 ATTN_XFER=2 PF_ADAPTIVE=1
    PF_PACE=1 COMPACT_SCALES=1 PF_COLD_FORK=1 SCATTER48=1 BATCH_CF=1 JOINT8=1
    OVERLAP16=1 ADAPT_BATCH=1 SHARE_PREFILL=1 EMBED_TP=1 MOE_SCATTER8=1
    WIDE_COST8=24,2.8,43,1.8 MOE_SCATTER5=1 WIDE_S=5 WIDE_COST5=24,2.0,40,1.1
    GROW_SLOTS=1 ADAPTIVE4=1 MOE_SCATTER4=3 RFP4=2 SHARD_KV=1 KV_SELFTEST=1
    IMAGE_PREFIXES=8 IMAGE_PREFIX_ROWS=160000 PF_YIELD_ROWS=1023 PF_TAIL_ROWS=4096
    PF_DECODE_TOKENS=4 DCP=4
    BUDGET=1 DRAFT1=4 WIDE=64 WIDE_COST=31,2.6,68,1.3 HEAD4_C1=1
    'CF_MLP=~/dsgb10/deep-pico-1214/confidence.bin' CF_ALPHA=1.0 CERT=1
    RING_DIRECT=2 WIDE_SH=1 WIDE_AR=2
    L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60
    PF_TUNE=hc,small,down=2560 DRAFT_MAX=7 DRAFT_DYN=4 REUSE_EXACT=2 END_EARLY=1
    RING_RSBAL=1 HEADG=2 GSAMPLE=1 GCOUPLE=0.8 GATE_SEP=1 COPY=1 COPY_LOG=1
    COPY_ENTER=12 COPY_SHARED=64 COPY_ROWS=64 NORM_EXACT=1 WIDE_EXACT=95
    WIDE_EXACT_MT=2 EXACT_SOLO=0 COPY_SW=1 COPY_DELTA=1 FAST_PROJ=1
    MOE_REDUX384=1 SKIP_POST_TIMER=1 PTX_PROJ=7 PF_CODED_GROUP=1 PF_PIPE=1
    SHARED_PREFIX="$shared" HOST_BCAST=3 PF_SHORT_RS=256 PF_PACK=16 PF_PACK_ROWS=1023
    PF_PACK_WARM=1 PREFIX_SNAP=1 MOE_FOLD=32 PF_HEAD=1 PF_WAIT_US=700 PF_PACK_SHARED=1
    COPY_MATCH=10 COPY_N0=63 COPY_EXIT=3 PF_BLOCK=1 ENGRAM_SPIN_US=4000
)
case "${PICO_NFS_RANK1:-0}" in
    0) ;;
    1) settings+=(RELEASE_PEERS_1=23) ;;
    *) fail 'PICO_NFS_RANK1 must be 0 or 1' ;;
esac
export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --session-gib 2 --slots 10 --big-slots 4 --medium-slots 4 --disk-gib $disk --disk-dir ~/dsgb10/deep-pico-1214/concurrent-spill --draft-head4 --draft-markov8 --spec-cost 24.0,3.8,3.3 --setenv CUDA_MODULE_LOADING=EAGER"
for setting in "${settings[@]}"; do DSGB10_ENGINE_ARGS+=" --setenv DSGB10_$setting"; done
if [[ -n ${PICO_VISION_SOCKET:-} ]]; then
    [[ $PICO_VISION_SOCKET =~ ^/[[:alnum:]_./-]+$ ]] || fail 'Use an absolute path without spaces for PICO_VISION_SOCKET'
    DSGB10_ENGINE_ARGS+=" --setenv DSGB10_VISION_SOCKET=$PICO_VISION_SOCKET"
fi
if [[ -n ${PICO_UNBOUND_DIR:-} ]]; then
    [[ $PICO_UNBOUND_DIR =~ ^/[[:alnum:]_./-]+$ ]] || fail 'Use an absolute path without spaces for PICO_UNBOUND_DIR'
    DSGB10_ENGINE_ARGS+=" --unbound-weights $PICO_UNBOUND_DIR/rank{rank}.dsw"
fi
if [[ "$1" == profile ]]; then
    printf '%s\n' "$DSGB10_ENGINE_ARGS" "$DSGB10_FRONT_ARGS"
    exit 0
fi

# Do not silently carry over an experimental adapter or routing override.
for name in DSGB10_OEA DSGB10_OEA_SOLO DSGB10_WIDE_OEA DSGB10_RELAX DSGB10_RELAX_P DSGB10_RELAX_THRESH DSGB10_LOOP_ADAPTER DSGB10_TUNE_FILE; do
    [[ -z ${!name:-} ]] || fail "Unset $name before using the release profile"
done
source "$src/engine/server/fleet.sh"
fleet_load "$FLEET"
if grep -Eq '^[A-Z0-9_]+=([^ ]*\.example\.invalid|192\.0\.2\.|198\.51\.100\.)' "$FLEET"; then
    fail 'Replace the example hostnames and addresses in your private fleet.conf'
fi
for peer in "${FLEET_WORKERS[@]}"; do
    [[ $peer != -* ]] || fail 'Invalid worker SSH destination'
done
verify_file "$tokenizer_hash" "$tokenizer"
[[ -x "$DSGB10_BIN" && -x "$DSGB10_FRONT_BIN" ]] || fail 'Run build.sh first'

if [[ "$1" == prepare ]]; then
    verify_file "$head_hash" "$here/../confidence.bin"
    mkdir -p "$state/concurrent-spill" "$state/bin"
    if [[ ! -e "$DSGB10_KEY_FILE" ]]; then
        (set -C; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$DSGB10_KEY_FILE")
    fi
    install -m 600 "$here/../confidence.bin" "$state/confidence.bin"
    for peer in "${FLEET_WORKERS[@]}"; do
        ssh -o BatchMode=yes -o ConnectTimeout=10 "$peer" "set -eu
            umask 077
            mkdir -p ~/dsgb10/deep-pico-1214/concurrent-spill ~/dsgb10/deep-pico-1214/bin
            cd ~/dsgb10/deep-pico-1214
            tmp=\$(mktemp ./confidence.XXXXXXXX)
            trap 'rm -f \"\$tmp\"' EXIT
            cat > \"\$tmp\"
            printf '%s  %s\n' '$head_hash' \"\$tmp\" | sha256sum --check --status
            mv \"\$tmp\" confidence.bin" < "$here/../confidence.bin"
    done
fi
[[ -s "$DSGB10_KEY_FILE" && -f "$DSGB10_KEY_FILE" ]] || fail 'Missing API key. Run serve.sh prepare'
(( (8#$(stat -c %a "$DSGB10_KEY_FILE") & 8#077) == 0 )) || fail "Use chmod 600 on $DSGB10_KEY_FILE"
verify_file "$head_hash" "$state/confidence.bin"
if [[ "$1" == check || "$1" == prepare ]]; then
    echo 'Local binaries, fleet syntax, tokenizer, API key permissions and confidence file passed'
    exit 0
fi
exec "$service" start
