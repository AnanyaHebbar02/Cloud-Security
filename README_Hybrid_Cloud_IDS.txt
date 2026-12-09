HOW TO RUN THE HYBRID CLOUD-EDGE IDS PIPELINE (MATLAB Online)

1. Upload ALL FIVE files into a single folder in MATLAB Online:
     - ML-EdgeIIoT_clean.csv              (your existing dataset)
     - run_hybrid_cloud_ids.m           (NEW: main hybrid stacking script)
     - train_ann_cloud_security.m       (your existing ANN module)
     - correlation_feature_selection.m  (your existing feature filter)
     - README_Hybrid_Cloud_IDS.txt      (this guide)

2. Set that folder as your Current Folder in MATLAB Online.
3. Open `run_hybrid_cloud_ids.m` and click Run (or type `run_hybrid_cloud_ids` in the Command Window).
4. Outputs generated automatically:
     - Console comparison table comparing Standalone ANN, Standalone Gradient Boosting,
       Weighted Soft-Voting Hybrid, and Proposed Hybrid Stacking Meta-Learner.
     - `hybrid_cloud_ids_results.csv` saved directly to your folder so you can paste the
       exact numbers into your conference paper.
     - Two publication-ready figures (Bar comparison chart + Hybrid Confusion Matrix).
     - Per-traffic-type accuracy breakdown across all cloud/edge attack categories.
