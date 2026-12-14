"""Single Source of Truth: Đường dẫn HDFS, tên cột schema và tham số mặc định."""

HDFS_NAMENODE_URI = "hdfs://namenode:9000"

# --- Đường dẫn HDFS chuẩn ---
HDFS_RAW_DIR = "/stacksample/raw"
HDFS_RAW_QUESTIONS_TSV = f"{HDFS_RAW_DIR}/questions_sample.tsv"
HDFS_RAW_TAGS_CSV = f"{HDFS_RAW_DIR}/Tags.csv"

HDFS_PROCESSED_CLEAN_PARQUET = "/stacksample/processed/questions_clean.parquet"
HDFS_FEATURES_TFIDF_PARQUET = "/stacksample/features/tfidf_features.parquet"

HDFS_MODELS_DIR = "/stacksample/models"
HDFS_CV_MODEL = f"{HDFS_MODELS_DIR}/cv_model"
HDFS_IDF_MODEL = f"{HDFS_MODELS_DIR}/idf_model"


def hdfs_kmeans_model_path(k: int) -> str:
    return f"{HDFS_MODELS_DIR}/kmeans_k{k}"


HDFS_RESULTS_DIR = "/stacksample/results"
HDFS_CLUSTER_ASSIGNMENTS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_assignments.parquet"
HDFS_METRICS_SUMMARY_CSV = f"{HDFS_RESULTS_DIR}/metrics_summary.csv"
HDFS_CLUSTER_TOP_TERMS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_top_terms.parquet"
HDFS_CLUSTER_TOP_TAGS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_top_tags.parquet"
HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET = f"{HDFS_RESULTS_DIR}/cluster_sample_questions.parquet"
HDFS_EXTERNAL_EVAL_JSON = f"{HDFS_RESULTS_DIR}/external_eval_metrics.json"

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

# --- Tham số mặc định ---
DEFAULT_SEED = 42
DEFAULT_SAMPLE_SIZE = 100_000
MIN_TOKEN_COUNT = 3
DEFAULT_VOCAB_SIZE = 15_000
DEFAULT_MIN_DF = 10.0
DEFAULT_MAX_DF = 0.45
DEFAULT_K_LIST = [8, 10, 12, 15, 20]
DEFAULT_BEST_K = 12
