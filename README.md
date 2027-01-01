# PIM-Net

Python 3.10+ · `settings.json`

```sh
python -m pip install "numpy>=1.26" "scipy>=1.11" "torch>=2.3"
python predict.py 0.5 --out state.npz
python train.py --sites 128 --updates 175 --device cuda --out fit.npz
python predict.py 0.5 --model fit.npz
```
