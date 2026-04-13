"""Entry-point shim – delegates to ami_clustering.analysis.compare_dtw.

Install the package first::

    pip install -e .

Then run directly::

    python compare_dtw_cluster.py
"""

from ami_clustering.analysis.compare_dtw import CompareDtwClusterRunner

if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    CompareDtwClusterRunner(n_clusters=4, seasons=["summer", "winter"]).run()
    print(f"Clustering took {(time.perf_counter() - t0) / 60:.2f} minutes")

