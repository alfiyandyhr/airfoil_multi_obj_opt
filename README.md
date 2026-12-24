# airfoil_multi_obj_opt

[Open the interactive dashboard on GitHub Pages](https://alfiyandyhr.github.io/airfoil_multi_obj_opt/) · [Open the original Dash app on Render](https://airfoil-multi-obj-opt-alfi.onrender.com/)

This contains the results of my multi-objective airfoil optimization project in my master's research.

## GitHub Pages dashboard

Compare the LHS, DCGAN, and DCGAN+GF designs in the drag-versus-lift plot. Select a point or choose an airfoil to see its metrics, CFD image, and geometry. The first-generation DCGAN+GF designs share CFD images and profiles with the corresponding DCGAN designs. The build checks their geometry inputs and aerodynamic coefficients before using those assets.

![Dashboard walkthrough showing how to explore the airfoil optimization results](assets/airfoil_opt_results.gif)

GitHub Actions builds and deploys the static dashboard from `main`. To preview it locally, run the following from the repository root and open [http://localhost:8000](http://localhost:8000).

```bash
npm ci
npm run build
python3 -m http.server 8000 --directory dist
```

## Run the dashboard locally

From the repository root, create a Conda environment and install the dependencies:

```bash
conda create -n airfoil-dashboard python=3.14 pip
conda activate airfoil-dashboard
python -m pip install -r requirements.txt
python run_dashboard.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). To start the dashboard again from the repository root without activating the environment, run `conda run --no-capture-output -n airfoil-dashboard python run_dashboard.py`.
