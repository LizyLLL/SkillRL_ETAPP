"""
Pre-download the Wikipedia Lucene index used by search_from_wikipedia.

This script downloads the 'wikipedia-kilt-doc' prebuilt index via pyserini
and copies it to a target directory so that subsequent runs can load it
directly from local disk without re-downloading (~16.5 GB).

Designed to be run on an **external machine** with good network connectivity.
The resulting index directory can then be copied / mounted to the training
cluster.

Usage (on external machine):
    pip install pyserini
    python download_wikipedia_index.py --output_dir /mnt/workspace/zeyang/ETAPP/Lucene

After running, the ETAPP Browser will automatically load the index from
the output directory instead of downloading it again.
"""

import argparse
import glob
import os
import shutil
import sys


def _has_lucene_files(directory):
    """Check whether directory looks like a valid Lucene index."""
    if not os.path.isdir(directory):
        return False
    for pattern in ["segments*", "*.cfs", "*.si", "*.cfe"]:
        if glob.glob(os.path.join(directory, pattern)):
            return True
    return False


def _locate_cached_index(cache_home):
    """Walk the pyserini cache to find the actual index directory."""
    for root, _dirs, files in os.walk(cache_home):
        if any(
            fname.startswith("segments") or fname.endswith(".cfs") or fname.endswith(".si")
            for fname in files
        ):
            return root
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Pre-download Wikipedia Lucene index for ETAPP"
    )
    parser.add_argument(
        "--output_dir",
        default="/data/oss_bucket_0/ETAPP/Lucene",
        help="Directory to store the downloaded index",
    )
    parser.add_argument(
        "--index_name",
        default="wikipedia-kilt-doc",
        help="Pyserini prebuilt index name",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip the verification step after download",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)

    # Step 1: Check if the index already exists
    if _has_lucene_files(output_dir):
        print(f"[INFO] Index already exists at: {output_dir}")
        if not args.skip_verify:
            print("[INFO] Verifying ...")
            try:
                from pyserini.search.lucene import LuceneSearcher
                searcher = LuceneSearcher(output_dir)
                hits = searcher.search("test", k=1)
                print(f"[OK] Verified ({len(hits)} hit(s))")
            except Exception as exc:
                print(f"[WARN] Verification failed: {exc}")
                print("[INFO] Delete the directory and re-run to re-download.")
        return

    # Step 2: Download via pyserini
    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        print("ERROR: pyserini is not installed. Run: pip install pyserini")
        sys.exit(1)

    print(f"[INFO] Downloading '{args.index_name}' via pyserini ...")
    print("[INFO] This may take a while (~16.5 GB).")
    searcher = LuceneSearcher.from_prebuilt_index(args.index_name)

    # Step 3: Locate cached index and copy to target
    pyserini_cache = os.path.join(os.path.expanduser("~"), ".cache", "pyserini")
    cached_index_dir = _locate_cached_index(pyserini_cache)

    if cached_index_dir is None:
        print(f"[WARN] Could not find cached index under {pyserini_cache}")
        print("[INFO] Manually copy the index directory to:", output_dir)
        return

    print(f"[INFO] Found cached index: {cached_index_dir}")
    os.makedirs(output_dir, exist_ok=True)

    if os.path.abspath(cached_index_dir) != os.path.abspath(output_dir):
        print(f"[INFO] Copying: {cached_index_dir} -> {output_dir}")
        for item in os.listdir(cached_index_dir):
            src = os.path.join(cached_index_dir, item)
            dst = os.path.join(output_dir, item)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        print(f"[OK] Copied to {output_dir}")

    # Step 4: Verify
    if not args.skip_verify:
        print("[INFO] Verifying copied index ...")
        verify_searcher = LuceneSearcher(output_dir)
        hits = verify_searcher.search("test", k=1)
        print(f"[OK] Verification passed ({len(hits)} hit(s))")

    print(f"\n{'='*60}")
    print(f"[DONE] Index ready at: {output_dir}")
    print()
    print("To use in ETAPP, either:")
    print("  1. Mount/copy this directory to the training machine")
    print(f"  2. Or set: export WIKIPEDIA_INDEX_PATH={output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
