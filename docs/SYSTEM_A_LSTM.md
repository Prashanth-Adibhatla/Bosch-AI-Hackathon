# System A: train the LSTM (BGL)

The model learns which log message usually comes next. Messages it did not expect get a high score.

## 1. Set up (Python 3.11 or newer)

Mac / Linux:
```bash
git clone https://github.com/Prashanth-Adibhatla/Bosch-AI-Hackathon.git
cd Bosch-AI-Hackathon
git checkout -b lstm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-lstm.txt -e .
```

Windows (PowerShell): same, but use these two lines for the environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On Windows, plain `pip` installs PyTorch without GPU support. That is fine: the training set is small
(about 20,000 events) and took 8 seconds on a Mac. For the GPU version, use the command from https://pytorch.org/get-started/locally/.

## 2. Copy the data

Put these files, sent by System C, into `data/processed/`. Do not parse the logs again: template IDs must match.
- `bgl_events.parquet`
- `bgl_labels_EVAL_ONLY.parquet` (only for the check in step 4; the model never reads it)

## 3. Train

```bash
python -m logpulse.detect.deeplog --quick
python -m logpulse.detect.deeplog
```
The first is a short test. The second trains, saves `models/lstm_bgl.pt` and writes `data/scores/lstm_bgl.parquet`.
Training stops by itself when the validation loss stops improving.

## 4. Check the result

```bash
python -m logpulse.eval.score_file data/scores/lstm_bgl.parquet
```
First run, days 30-90: LSTM alone F1 0.52; existing filter alone 0.836; both together 0.829.

To improve it, change one setting at a time and repeat steps 3 and 4, for example:
```bash
python -m logpulse.detect.deeplog --history 20 --hidden 64 --layers 1
```
Run the check with `--final` (days 90+) once, after the settings are fixed. Choosing settings on those days makes the result invalid.

## 5. Send back to System C

`data/scores/lstm_bgl.parquet`, `models/lstm_bgl.pt` and the output of step 4. Git ignores both files, so share them directly.

## How it works
- Training: days 0-30, no labels. The last 10% of those days is validation.
- A message repeated in the same midplane within 60 seconds counts once, so error storms do not dominate.
- Input: the last 10 messages of one midplane. Model: embedding 64, two LSTM layers of 128.
- Surprise = -log(probability of the message that came). A window's score is the mean of its three biggest surprises, scaled to 0-1 using days 30-90.
- A message type never seen in training gets the maximum for its first 10 appearances, then is skipped.
