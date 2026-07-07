# Shape-Aware Product Damage Severity Classifier

## Dataset

Download a damage classification dataset from Kaggle, e.g.:

https://www.kaggle.com/datasets/lplab/real-car-damage

Organize images under `dataset/train/` and `dataset/val/` into folders named like:
- `car_minor/`, `car_severe/`, `car_completely_damaged/`
- `bottle_minor/`, `bottle_severe/`, `bottle_completely_damaged/`
- `box_minor/`, `box_severe/`, `box_completely_damaged/`

The prefix before the underscore is the product name; the part after is the damage level.

## Steps

1. `pip install -r requirements.txt`
2. `python model/train.py`
3. `python backend/app.py`
4. Open `frontend/index.html` in a browser
