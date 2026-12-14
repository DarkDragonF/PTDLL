"""Stage 5 (Cục bộ - TV5): Sinh các biểu đồ 300 DPI và bảng hồ sơ cụm cho báo cáo Word.

Đầu vào: outputs/hdfs_exports/
Đầu ra : outputs/figures/{fig_elbow_silhouette.png, fig_cluster_sizes.png, fig_cluster_tag_heatmap.png, fig_svd_2d.png}
         outputs/tables/{cluster_profiles.csv, cluster_profiles.md}
"""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5: Trực quan hóa kết quả phân cụm")
    parser.add_argument("--exports-dir", default="outputs/hdfs_exports")
    parser.add_argument("--figures-dir", default="outputs/figures")
    parser.add_argument("--tables-dir", default="outputs/tables")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO (TV5):
    # 1. Đọc metrics_summary.csv, cluster_top_terms.parquet, cluster_top_tags.parquet, cluster_sample_questions.parquet
    # 2. Vẽ 4 biểu đồ PNG 300 DPI vào args.figures_dir
    # 3. Xuất bảng hồ sơ cụm cluster_profiles.csv và cluster_profiles.md vào args.tables_dir
    raise NotImplementedError(f"TV5 cần cài đặt Stage 5 (exports={args.exports_dir})")


if __name__ == "__main__":
    main()
