"""Single Source of Truth: Đường dẫn HDFS, tên cột schema và tham số mặc định."""

HDFS_NAMENODE_URI = "hdfs://namenode:9000"

# --- Đường dẫn HDFS chuẩn ---
HDFS_ROOT_DIR = "/stacksample"
HDFS_RAW_DIR = f"{HDFS_ROOT_DIR}/raw"
HDFS_RAW_QUESTIONS_TSV = f"{HDFS_RAW_DIR}/questions_sample.tsv"
HDFS_RAW_TAGS_CSV = f"{HDFS_RAW_DIR}/Tags.csv"

HDFS_PROCESSED_DIR = f"{HDFS_ROOT_DIR}/processed"
HDFS_PROCESSED_CLEAN_PARQUET = f"{HDFS_PROCESSED_DIR}/questions_clean.parquet"

HDFS_FEATURES_DIR = f"{HDFS_ROOT_DIR}/features"
HDFS_FEATURES_TFIDF_PARQUET = f"{HDFS_FEATURES_DIR}/tfidf_features.parquet"

HDFS_MODELS_DIR = f"{HDFS_ROOT_DIR}/models"
HDFS_CV_MODEL = f"{HDFS_MODELS_DIR}/cv_model"
HDFS_IDF_MODEL = f"{HDFS_MODELS_DIR}/idf_model"


def hdfs_kmeans_model_path(k: int) -> str:
    """Trả về đường dẫn HDFS cho mô hình KMeans với số cụm k."""
    return f"{HDFS_MODELS_DIR}/kmeans_k{k}"


HDFS_RESULTS_DIR = f"{HDFS_ROOT_DIR}/results"
HDFS_CLUSTER_ASSIGNMENTS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_assignments.parquet"
HDFS_METRICS_SUMMARY_CSV = f"{HDFS_RESULTS_DIR}/metrics_summary.csv"
HDFS_CLUSTER_TOP_TERMS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_top_terms.parquet"
HDFS_CLUSTER_TOP_TAGS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_top_tags.parquet"
HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_sample_questions.parquet"
HDFS_EXTERNAL_EVAL_JSON = f"{HDFS_RESULTS_DIR}/external_eval_metrics.json"

HDFS_REQUIRED_DIRS = (
    HDFS_RAW_DIR,
    HDFS_PROCESSED_DIR,
    HDFS_FEATURES_DIR,
    HDFS_MODELS_DIR,
    HDFS_RESULTS_DIR,
)


def with_hdfs_uri(path: str) -> str:
    """Chuẩn hóa đường dẫn HDFS thành URI đầy đủ hdfs://namenode:9000/..."""
    if path.startswith("hdfs://"):
        return path
    normalized = path if path.startswith("/") else f"/{path}"
    return f"{HDFS_NAMENODE_URI}{normalized}"


# --- Đường dẫn cục bộ mặc định ---
LOCAL_DATA_RAW_DIR = "data/raw"
LOCAL_DATA_STAGED_DIR = "data/staged"
LOCAL_RAW_QUESTIONS_CSV = f"{LOCAL_DATA_RAW_DIR}/Questions.csv"
LOCAL_RAW_TAGS_CSV = f"{LOCAL_DATA_RAW_DIR}/Tags.csv"
LOCAL_STAGED_QUESTIONS_TSV = f"{LOCAL_DATA_STAGED_DIR}/questions_sample.tsv"

LOCAL_OUTPUTS_EXPORTS_DIR = "outputs/hdfs_exports"
LOCAL_OUTPUTS_FIGURES_DIR = "outputs/figures"
LOCAL_OUTPUTS_TABLES_DIR = "outputs/tables"

# --- Tên cột chuẩn giữa các Stage ---
COL_ID = "id"
COL_CREATION_DATE = "creation_date"
COL_SCORE = "score"
COL_TITLE = "title"
COL_BODY = "body"
COL_CLEAN_TEXT = "clean_text"
COL_TOKENS = "tokens"
COL_TOKEN_COUNT = "token_count"
COL_RAW_FEATURES = "raw_features"
COL_TFIDF_RAW = "tfidf_raw"
COL_FEATURES = "features"
COL_CLUSTER_ID = "cluster_id"
COL_DIST_TO_CENTROID = "dist_to_centroid"

# Cột bổ sung trong các bảng kết quả & đánh giá (Stage 3 & Stage 4)
COL_TAG = "tag"
COL_TAG_COUNT = "tag_count"
COL_TAG_RATIO_IN_CLUSTER = "tag_ratio_in_cluster"
COL_RANK = "rank"
COL_TAGS = "tags"
COL_CLUSTER_SIZE = "cluster_size"
COL_TOP_TERMS = "top_terms"
COL_TOP_WEIGHTS = "top_weights"
COL_EXPERIMENT = "experiment"
COL_K = "k"
COL_TRAINING_COST = "training_cost"
COL_SILHOUETTE_COSINE = "silhouette_cosine"
COL_RUNTIME_SEC = "runtime_sec"

# --- Tham số mặc định ---
DEFAULT_SEED = 42
DEFAULT_SAMPLE_SIZE = 100_000
MIN_TOKEN_COUNT = 3
DEFAULT_VOCAB_SIZE = 15_000
DEFAULT_MIN_DF = 10.0
DEFAULT_MAX_DF = 0.45
DEFAULT_K_LIST = [8, 10, 12, 15, 20]
DEFAULT_BEST_K = 12

# --- Profile tài nguyên YARN & Spark theo cấu hình máy (Mục 3.4) ---
RESOURCE_PROFILES = {
    "8gb": {
        "sample_size": 50_000,
        "yarn_memory_mb": 4096,
        "yarn_max_alloc_mb": 3072,
        "yarn_vcores": 2,
        "driver_memory": "1g",
        "executor_memory": "1g",
        "num_executors": 1,
        "executor_cores": 2,
        "executor_overhead": "384m",
        "shuffle_partitions": 16,
        "vocab_size": 10_000,
    },
    "16gb": {
        "sample_size": 100_000,
        "yarn_memory_mb": 8192,
        "yarn_max_alloc_mb": 4096,
        "yarn_vcores": 4,
        "driver_memory": "2g",
        "executor_memory": "2g",
        "num_executors": 2,
        "executor_cores": 2,
        "executor_overhead": "512m",
        "shuffle_partitions": 32,
        "vocab_size": 15_000,
    },
}
