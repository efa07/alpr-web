# Plate reader

Needs Linux (x86_64), Python 3.11 to 3.13, and internet for setup and first start.

## Set up (once)
    sudo apt update && sudo apt install -y python3 python3-venv unzip
    unzip alpr-web.zip
    cd alpr-web
    ./setup.sh

## Run
    ./run.sh

Open http://localhost:8000. Stop with Ctrl+C. The first start downloads the models.

## Problems
- "Permission denied": run `bash setup.sh`, then `bash run.sh`.
- Port 8000 in use: `PORT=8080 ./run.sh`
- A half-finished setup: `rm -rf .venv && ./setup.sh`

## Live camera
Put your camera login in `camera.env`, then `chmod 600 camera.env` and `./run.sh`.
Captures are saved in `captures/`.
# alpr-web
