source ./.venv/Scripts/activate
python train.py --config "config.yaml"
fastapi dev app.py