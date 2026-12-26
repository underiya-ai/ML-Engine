ML Engine runner
================

Runs the hyperparameter search of your trainings on this computer, when you choose
"Run on: My computer" on a training approval. Only the training rows of trainings you
approved come here; the settings it finds and their scores go back. The server checks
them, fits the final model and scores it on test rows that never leave the server.

1. Install Python 3.12 (https://www.python.org/downloads/), if you do not have it.
2. In this folder, in PowerShell:
       powershell -ExecutionPolicy Bypass -File .\setup.ps1
3. Connect (the token comes from the Compute page; it is shown once):
       .\run.cmd connect
4. Start it, and keep the window open:
       .\run.cmd run

Ctrl+C stops the runner; a search that was running goes back to the server's queue.
"python mlengine_runner.py forget" deletes the saved token.
