"""
Poor Man's Configurator. Probably a terrible idea. Example usage:
$ python train.py config/override_file.py --batch_size=32
this will first run config/override_file.py, then override batch_size to 32

The code in this file will be run as follows from e.g. train.py:
>>> exec(open('configurator.py').read())

So it's not a Python module, it's just shuttling this code away from train.py
The code in this script then overrides the globals()

I know people are not going to love this, I just really dislike configuration
complexity and having to prepend config. to every single variable. If someone
comes up with a better simple Python solution I am all ears.
"""

import builtins
import sys
from ast import literal_eval

from experiment_config import load_experiment
from model_config import load_model_spec

arguments = sys.argv[1:]

# Python config files establish the architecture/data baseline first.
for arg in arguments:
    if '=' not in arg:
        assert not arg.startswith('--')
        config_file = arg
        print(f"Overriding config with {config_file}:")
        with open(config_file) as f:
            print(f.read())
        with open(config_file) as f:
            exec(builtins.compile(f.read(), config_file, 'exec'))

# A versioned model spec supplies architecture and must precede the experiment,
# whose batch derivation reads block_size.
if 'model_spec' in globals():
    model_arguments = [arg for arg in arguments if arg.startswith('--model_spec=')]
    if len(model_arguments) > 1:
        raise ValueError("only one --model_spec JSON may be supplied")
    if model_arguments:
        model_spec = model_arguments[0].split('=', 1)[1]
    if model_spec:
        loaded_model = load_model_spec(model_spec)
        print(
            f"Loading model {loaded_model['name']} from {model_spec} "
            f"(sha256 {loaded_model['sha256']})"
        )
        for key, value in loaded_model['overrides'].items():
            if key not in globals():
                raise ValueError(f"Model spec resolved unknown config key: {key}")
            globals()[key] = value
        model_spec_name = loaded_model['name']
        model_spec_sha256 = loaded_model['sha256']

# A versioned experiment JSON is applied after the baseline and before explicit
# CLI overrides. Hyperparameters are never loaded from environment variables.
experiment_arguments = [arg for arg in arguments if arg.startswith('--experiment=')]
if len(experiment_arguments) > 1:
    raise ValueError("only one --experiment JSON may be supplied")
if experiment_arguments:
    experiment_path = experiment_arguments[0].split('=', 1)[1]
    loaded_experiment = load_experiment(experiment_path, globals())
    print(
        f"Loading experiment {loaded_experiment['name']} from {experiment_path} "
        f"(sha256 {loaded_experiment['sha256']})"
    )
    for key, value in loaded_experiment['overrides'].items():
        if key not in globals():
            raise ValueError(f"Experiment resolved unknown config key: {key}")
        globals()[key] = value
    experiment = experiment_path
    experiment_name = loaded_experiment['name']
    experiment_sha256 = loaded_experiment['sha256']
    experiment_canonical_json = loaded_experiment['canonical_json']

# Explicit CLI overrides are retained for local debugging and always win.
for arg in arguments:
    if '=' not in arg or arg.startswith('--experiment='):
        continue
    assert arg.startswith('--')
    key, val = arg.split('=', 1)
    key = key[2:]
    if key in globals():
        try:
            attempt = literal_eval(val)
        except (SyntaxError, ValueError):
            attempt = val
        if type(attempt) is not type(globals()[key]):
            raise TypeError(
                f"Config key {key} requires {type(globals()[key]).__name__}, "
                f"got {type(attempt).__name__}"
            )
        print(f"Overriding: {key} = {attempt}")
        globals()[key] = attempt
    else:
        raise ValueError(f"Unknown config key: {key}")
