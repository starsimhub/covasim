#!/usr/bin/env python3

'''
Run the non-tutorial examples using pytest
'''

import os
import sys
import subprocess
import sciris as sc
from pathlib import Path

examples_dir = Path(sc.thisdir(__file__))

def run_example(name):
    '''
    Execute an example py script in its own process

    Args:
        name (str): the filename
    '''
    env = {**os.environ, 'MPLBACKEND':'agg'} # To avoid graphs from appearing -- if you want them, run the examples directly
    subprocess.run([sys.executable, name], cwd=examples_dir, env=env, check=True)
    return


def test_run_scenarios():
    run_example("run_scenarios.py")

def test_run_sim():
    run_example("run_sim.py")

def test_simple():
    run_example("simple.py")


#%% Run as a script
if __name__ == '__main__':

    T = sc.tic()

    test_run_scenarios()
    test_run_sim()
    test_simple()

    sc.toc(T)
    print('Done.')
