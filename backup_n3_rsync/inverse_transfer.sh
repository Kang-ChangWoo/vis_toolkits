REMOTE="rvi@n3.unist.info"
REMOTE_PORT=55555
REMOTE_DIR="/data/changwoo/matterport3d_0303renew"
LOCAL_DIR="/home/rvi-lab/workspace/sound-spaces/dataset_simplified"
MAX_JOBS=4

transfer_scene() {
    local scene=$1
    local dest="$LOCAL_DIR/$scene"
    mkdir -p "$dest/erp_depth" "$dest/audio_wav" "$dest/ambi1_npy"

    # erp_depth/*.npy
    while ! rsync -avz --partial \
        -e "ssh -p $REMOTE_PORT -o ServerAliveInterval=15" \
        --include="*.npy" --exclude="*" \
        "$REMOTE:$REMOTE_DIR/$scene/erp_depth/" \
        "$dest/erp_depth/"; do
        echo "[$scene] Retrying erp_depth in 3s..."; sleep 3
    done

    # audio_wav/*.wav
    while ! rsync -avz --partial \
        -e "ssh -p $REMOTE_PORT -o ServerAliveInterval=15" \
        --include="*.wav" --exclude="*" \
        "$REMOTE:$REMOTE_DIR/$scene/audio_wav/" \
        "$dest/audio_wav/"; do
        echo "[$scene] Retrying audio_wav in 3s..."; sleep 3
    done

    # ambi1_npy/*.npy (exclude *_original.npy)
    while ! rsync -avz --partial \
        -e "ssh -p $REMOTE_PORT -o ServerAliveInterval=15" \
        --exclude="*_original.npy" --include="*.npy" --exclude="*" \
        "$REMOTE:$REMOTE_DIR/$scene/ambi1_npy/" \
        "$dest/ambi1_npy/"; do
        echo "[$scene] Retrying ambi1_npy in 3s..."; sleep 3
    done

    echo "=== $scene done ==="
}

export -f transfer_scene
export REMOTE REMOTE_PORT REMOTE_DIR LOCAL_DIR

# List remote scene directories
scenes=$(ssh -p $REMOTE_PORT -o ServerAliveInterval=15 $REMOTE \
    "ls -d ${REMOTE_DIR}/*/ 2>/dev/null | xargs -n1 basename")

echo "Transferring $(echo "$scenes" | wc -w) scenes with $MAX_JOBS parallel jobs..."

echo "$scenes" | xargs -n1 -P $MAX_JOBS -I {} bash -c 'transfer_scene "$@"' _ {}

echo "ALL DONE!"
