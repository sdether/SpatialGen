# Single image-to-3D scene on MPS or CUDA. Usage: bash scripts/infer_spatialgen_i2s_local.sh <scenes_dir> [scene_id]
# <scenes_dir> is the unzipped SpatialGen-Testset (holds scene_*/).
set -e
export PYTHONPATH=$PYTHONPATH:$PWD
export PYTORCH_ENABLE_MPS_FALLBACK=1

SCENES_DIR=${1:?usage: $0 <scenes_dir> [scene_id]}
SCENE_ID=${2:-scene_00000}
# the loader reads every scene in the split, so list only the requested one
SPLIT=$(mktemp)
trap 'rm -f "$SPLIT"' EXIT
echo "$SCENE_ID" > "$SPLIT"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.6}

python src/inference_sd.py \
    --config_file configs/test_spatialgen_sd21.yaml \
    --tag Img23D_mac \
    --seed 2025 \
    --infer_tag=16view \
    --guidance_scale 3.5 \
    --scene_id="$SCENE_ID" \
    --output_dir ./out \
    opt.pretrained_model_name_or_path=spatialgen_ckpts \
    opt.test_data_dir="$SCENES_DIR" \
    opt.test_split_file="$SPLIT" \
    opt.input_res=512 \
    opt.num_input_views=1 \
    opt.num_views=16 \
    opt.prediction_type=v_prediction \
    opt.use_layout_prior=true \
    opt.use_scene_coord_map=true \
    opt.use_metric_depth=false \
    opt.input_concat_binary_mask=true \
    opt.input_concat_warpped_image=true \
    opt.spatiallm_data_dir=./none \
    opt.structured3d_data_dir=./none \
    opt.trajectory_sampler_type=spiral
