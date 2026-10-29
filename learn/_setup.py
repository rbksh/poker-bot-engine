"""Lets the lesson scripts import the bot package without installing it."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "python"))
sys.path.insert(0, os.path.join(_here, "..", "sim"))
