# Shape-Aware Product Damage Severity Classifier

## Dataset

https://www.kaggle.com/datasets/lplab/real-car-damage

Organize images under `dataset/train/` and `dataset/val/` into folders named like:
- `car_minor/`, `car_severe/`, `car_completely_damaged/`
- `bottle_minor/`, `bottle_severe/`, `bottle_completely_damaged/`
- `box_minor/`, `box_severe/`, `box_completely_damaged/`

The prefix before the underscore is the product name; the part after is the damage level.

## Local

1. `pip install -r requirements.txt`
2. `python model/train.py`
3. `python backend/app.py`
4. Open `frontend/index.html`

## Deploy

### Backend on Render (Docker)

1. Push this repo to GitHub.
2. On [render.com](https://render.com), create a **Web Service**.
3. Connect your GitHub repo.
4. Set:
   - **Name**: `damage-classifier-api`
   - **Region**: `Singapore`
   - **Branch**: `main`
   - **Runtime**: `Docker` (important — not Python)
   - **Plan**: `Free`
5. Click **Create Web Service**. Render will build using the `Dockerfile`.
6. After deploy, copy the `.onrender.com` URL.

### Frontend on Vercel

1. On [vercel.com](https://vercel.com), create a new project.
2. Connect the same GitHub repo.
3. Set **Root Directory** to `frontend/`.
4. Deploy.
5. In `frontend/index.html`, replace `var API = 'http://127.0.0.1:5000'` with your Render URL (e.g. `var API = 'https://your-app.onrender.com'`).
6. Push the change — Vercel auto-redeploys.
