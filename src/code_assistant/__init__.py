"""The /code command: the local model writes a short script on tested project modules, and it is run and repaired."""

# Kept here so that the guard and the prompt do not import pandas and the training libraries.
KIT_FUNCTIONS = ("load", "cross_validate", "save_submission", "save_table")
