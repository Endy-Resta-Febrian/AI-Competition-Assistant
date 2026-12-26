import sys

from src.run_log import tracker
from src.task_intelligence.cli import main


sys.exit(tracker.run("src.task_intelligence", main))
