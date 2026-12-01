# Paper reproduction files

The main TNDC entry point is at the repository root. The legacy/ directory preserves
experiment sources and numerical records used by the paper, without substituting
later research experiments. See [external downloads](../docs/DOWNLOADS.md).

Generated binary inputs are stored separately. artifacts_manifest.json records
their relative filenames, sizes, and SHA-256 checksums; these files are not
downloadable pretrained weights. The author's archive places them in artifacts/
beside this repository.

~~~bash
python tools/verify_artifacts.py --artifacts /path/to/artifacts
python tools/prepare_workspace.py --artifacts /path/to/artifacts --data-root /path/to/datasets --models-root /path/to/models --output /path/to/new_runtime
~~~

The relocation command makes a separate working copy and records all path
substitutions. Run individual experiment scripts from that copy on Linux;
historical scheduling controllers are not portable entry points. Dataset and model
downloads are not performed automatically. Binary feature caches can contain old
absolute image paths; the main entry supports explicit path rebasing.

Exact replay requires preserved noisy labels, splits, ordered feature caches,
and arbitration decisions. Re-running MLLM inference may produce different
decisions even with the same seed. This release performs packaging, source
integrity checks, and CPU tests; it does not claim a fresh full GPU reproduction.
