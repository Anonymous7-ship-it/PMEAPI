import torch
import os

# Device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"[config] Using device: {DEVICE}")

# Paths
ROOT_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(ROOT_DIR, "data")
RESULTS_DIR     = os.path.join(ROOT_DIR, "results")
PATCH_DIR       = os.path.join(RESULTS_DIR, "patches")
PLOTS_DIR       = os.path.join(RESULTS_DIR, "plots")
GRADCAM_DIR     = os.path.join(RESULTS_DIR, "gradcam_examples")
CHECKPOINT_DIR  = os.path.join(RESULTS_DIR, "checkpoints")

for d in [DATA_DIR, PATCH_DIR, PLOTS_DIR, GRADCAM_DIR, CHECKPOINT_DIR]:
    os.makedirs(d, exist_ok=True)

PATCH_PATH      = os.path.join(PATCH_DIR, "patch.pt")
THRESHOLD_PATH  = os.path.join(CHECKPOINT_DIR, "fs_threshold.pt")
BBOX_PATH       = os.path.join(CHECKPOINT_DIR, "keypoint_bboxes.pt")
RESULTS_PATH    = os.path.join(RESULTS_DIR, "results.pt")

# Data
IMAGE_SIZE      = 224
BATCH_SIZE      = 32
NUM_WORKERS     = 4
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]

# Model
MODEL_NAME      = "resnet50"

# Attack
PATCH_RATIO     = 0.40
PATCH_SIZE_PX   = int(IMAGE_SIZE * PATCH_RATIO)
TARGET_CLASS    = 3
PATCH_STEPS     = 1000
PATCH_LR        = 0.1
PATCH_BATCH     = 16
PATCH_ROTATION  = 22.5
ATTACK_TEST_N   = 200

# Reproducible patch placement.
# apply_patch() seeds the (row, col) position draw with this constant
# whenever augment=False and no explicit seed is passed, so evaluation
# calls reproduce identical placements. Training calls (augment=True)
# are unaffected and continue drawing fresh random positions.
PATCH_PLACEMENT_SEED = 42

# Stage 1: Classical detection
GRID_CELLS       = 32
KP_SIGMA         = 1.2
KP_THRESH_PCTILE = 90
KP_MIN_AREA_FRAC = 0.05
KP_MAX_AREA_FRAC = 0.30
CLASSICAL_TEST_N = 500

# Stage 2: Feature squeezing
FS_BIT_DEPTH     = 2
FS_MEDIAN_K      = 3
FS_THRESH_SWEEP  = [i/20 for i in range(1, 21)]
FS_MAX_FPR       = 0.10
FS_VAL_N         = 200

# Stage 3: GradCAM masking
GRADCAM_LAYER    = "layer4"
GRADCAM_THRESH   = 0.15
MASK_FILL        = IMAGENET_MEAN
GRADCAM_EXAMPLES = 10

# Evaluation
EVAL_TEST_N      = 1000
BASELINES        = ["no_defense", "jpeg", "feature_squeeze",
                    "gradcam_only", "hybrid", "pmeapi"]
JPEG_QUALITY     = 75

# PMEAPI -- Probabilistic Multi-Evidence Adversarial Patch Inference.
# Beta calibration parameters are computed at runtime and saved to
# CHECKPOINT_DIR/pmeapi_params.pt.
PMEAPI_TARGET_FPR     = 0.01
PMEAPI_SOFT_THRESHOLD = 0.50
PMEAPI_HARD_THRESHOLD = 0.90
PMEAPI_PRIOR_LOG_ODDS = 0.0

# ImageNette label (0-9) -> ImageNet class index
IMAGENETTE_TO_IMAGENET = {
    0: 0,    # tench
    1: 217,  # English springer
    2: 482,  # cassette player
    3: 491,  # chain saw
    4: 497,  # church
    5: 566,  # French horn
    6: 569,  # garbage truck
    7: 571,  # gas pump
    8: 574,  # golf ball
    9: 701,  # parachute
}