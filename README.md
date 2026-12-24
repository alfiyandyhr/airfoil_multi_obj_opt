# airfoil_multi_obj_opt
This contains the results of my multi-objective airfoil optimization project in my master's research.

## Run the dashboard locally

From the repository root, create a Conda environment and install the dependencies:

```bash
conda create -n airfoil-dashboard python=3.14 pip
conda activate airfoil-dashboard
python -m pip install -r requirements.txt
python run_dashboard.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). To start the dashboard again from the repository root without activating the environment, run `conda run --no-capture-output -n airfoil-dashboard python run_dashboard.py`.
