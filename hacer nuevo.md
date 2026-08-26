python scripts/compute_ignition_stats.py --samples 200 --spatial-stride 4
python scripts/precompute_data.py --split temporal_strict --start_year 2009 --end_year 2024 \
    --test_deployment_ratio 100.0 --all_fires
python scripts/train_ignition.py --data_dir data/processed/patches_temporal_strict --epochs 30 --augment
