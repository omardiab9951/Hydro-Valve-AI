# Model simulation inputs

Each model folder contains one unlabeled `simulation.csv` with 20 randomly selected held-out input rows. Classifier datasets contain horizon-prefixed feature columns; policy datasets contain per-horizon class probabilities and sensor-evidence inputs. These files are for inference simulation, not training or evaluation. The extra 9.0-10.0 second bundle is exploratory. Regenerate with `make_model_simulation_datasets.py`.
