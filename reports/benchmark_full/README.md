# Complete private benchmark acceptance

Scorer 0.1.2 independently reproduced **225 baseline entries and 28 analysis tables** from the released data and predictions, including original fixed-arm secondary criteria. All 1485 summary metric values match at six decimal places; detailed metrics use rtol=atol=1e-12.

The two exports have identical checksums for 633 files. Manifest SHA-256: `4039f03841c6da013cdb64e03b68ffc291bf410bc49ab5fc6224c8a0db36b354`. The archive contains 634 files including that manifest, and its CRC check passed.

Uncompressed: 919,213,175 bytes. ZIP: 887,819,059 bytes. SHA-256: `a2cafa63843913b6db0421d6e0d9ee588093edcbad1fe98b02161c16454c8964`. One proposed ZIP upload fits the verified [Zenodo limits](https://help.zenodo.org/docs/deposit/manage-files/). No upload occurred.

The H1 local-LightGBM CLI nMAE is 0.044152848568, matching the manuscript at its reported precision. Baseline self-harm is zero. Missing yhat fails with exit code 2.

## Isolated reproduction

Python: `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID\outputs\benchmark_full_env_v1\Scripts\python.exe`. Research packages safegrid, Torch, LightGBM, scikit-learn and Flower are absent. Every installed scorer module matches the candidate bytes. The runtime versions match the approved plan. Reproduction used 24 independent CPU workers and one numerical/Arrow thread per worker.

Run from the extracted candidate with Python 3.11.9:

```text
python -c "import shutil; shutil.copytree('scorer', '../scorer_build')"
python -m pip install numpy==2.3.5 pandas==2.3.3 pyarrow==18.1.0 PyYAML==6.0.3 scipy==1.17.1 tzdata==2026.2 pytz==2026.2 python-dateutil==2.9.0.post0 six==1.17.0 ../scorer_build
safegrid-bench score baselines/local_lgbm_h1.parquet --split h1_2025
python -m safegrid_bench.reproduce --root . --out ../reproduction.json --workers 24
```

Scoring needs no network after installation. Pip build intermediates must stay outside an immutable candidate if checking its full file manifest; installing a copied scorer directory is the verified approach. Training-budget and provenance records are checksummed metadata, not remeasured training/network costs. Model fitting and selection are absent from this acceptance check.

## Files and outstanding author actions

[Private ZIP](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/SAFE-GRID-DA20-private-candidate-v1.zip>)

[Paper B draft](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/completed_b_20261111_v2/PAPER_B.md>)

[Full scientific summary](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/completed_b_20261111_v2/SUMMARY.md>)

Final authors/order/affiliations, venue, benchmark name, source-licence sign-off and repository-owner public-release consent remain pending. Zenodo showed Log in in the inspected session, so draft DOI reservation is UNKNOWN pending authenticated access. The input archive DOI 10.5281/zenodo.23856424 is not a benchmark DOI.

The original Word article is a different three-dataset experiment. Its table/checkpoint and SHAP provenance remain unresolved; see reports/manuscript_review/. Original clean and tracked Word revisions are not completed. The configured renderer lacks LibreOffice and Word; no unrendered Word revision is presented as final. The documents skill requires rendering and inspecting page images before delivery.
