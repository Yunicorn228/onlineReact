"""Env setup: uses React wikienv and wrappers. Data from execution root/data."""

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_DIR)
for p in (os.path.join(_DIR, "React"), os.path.join(_PARENT, "React")):
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

import requests
import wikienv
import wrappers

# Data from execution root (works when deployed standalone)
wrappers.DATA_DIR = os.path.join(_DIR, "data")

env = wikienv.WikiEnv()
env = wrappers.HotPotQAWrapper(env, split="dev")
env = wrappers.LoggingWrapper(env)


def step(env, action):
    for _ in range(10):
        try:
            return env.step(action)
        except requests.exceptions.Timeout:
            pass
