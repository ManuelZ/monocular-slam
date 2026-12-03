import os

W_TARGET = 640
DEBUG = False
PROFILE = False  # time pipeline stages and print periodic performance reports
BASE_PATH = os.environ.get("KITTI_DATASET", "dataset")  # path to the KITTI odometry dataset/ folder
MATCH_METHOD="brute_force"  # flann_ratio_test, brute_force_ratio_test, brute_force

# Max distance (px) from point to epipolar line to be considered an inlier (typically 1-3).
RANSAC_THRESHOLD = 0.1
RANSAC_PROB = 0.9999

RANSAC_MAX_ITERS = 2000
KITTI_SEQUENCE = "00"

DETECTOR = "sift"  # rootsift, asift, sift
DETECTOR_PARAMS = {
    "nfeatures": 0,           # 0 = no limit
    "contrastThreshold": 0.005,  # default: 0.04 (lower = more features)
    "edgeThreshold": 10,      # default: 10
}

# Frame quality
BLUR_THRESHOLD = 25  # Variance of Laplacian below this -> frame skipped

# Matching & pose estimation
MIN_MATCHES = 8       # Minimum descriptor matches for essential matrix estimation
MIN_INLIERS = 10      # Minimum chirality inliers from recoverPose

# Triangulation quality
MIN_PARALLAX_DEG = 0.8  # Minimum parallax angle for triangulated points (degrees)

# Essential matrix validation
E_SVD_RTOL = 1e-3     # Relative tolerance for singular value equality check
E_SVD_ATOL = 1e-6     # Absolute tolerance for third singular value (should be ~0)