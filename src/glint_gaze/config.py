# ─────────────────────────────────────────────
#  Glint & Gaze System — Configuration
# ─────────────────────────────────────────────

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720

# Gaze branch
GAZE_BUFFER_SIZE       = 150   # frames fed into LSTM
GAZE_MIN_FRAMES        = 30    # minimum frames before scoring
LSTM_MODEL_PATH        = "models/gaze_lstm.keras"

# Glint branch
GLINT_MODEL_PATH       = "models/glint_cnn.keras"
EYE_CROP_PAD           = 0.25  # fractional padding around iris bbox

# Fusion weights  (must sum to 1.0)
WEIGHT_GLINT           = 0.55
WEIGHT_GAZE            = 0.45

# Risk thresholds
RISK_LOW               = 0.30
RISK_MODERATE          = 0.55
RISK_HIGH              = 0.75

# Report
REPORT_UPDATE_EVERY    = 45    # frames between report refreshes
SMOOTHING_ALPHA        = 0.15  # EMA smoothing on scores

# MediaPipe iris landmark indices
LEFT_IRIS_INDICES  = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]

# Colours (BGR)
COL_OK       = (80,  200, 80)
COL_MODERATE = (30,  165, 255)
COL_HIGH     = (50,  50,  230)
COL_TEXT     = (240, 240, 240)
COL_PANEL    = (20,  20,  30)
