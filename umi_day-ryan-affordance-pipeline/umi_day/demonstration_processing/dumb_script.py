from omegaconf import DictConfig
from utils.generic_util import iterate_demonstrations
from glob import glob

demonstrations_dir = "/home/jgoler/2025-05-09"
demonstrations_dir = "/home/jgoler/OBJECT-MANIPULATION-DEMONSTRATIONS/"

get_demonstration_iterator = lambda demo_type=None: iterate_demonstrations(demonstrations_dir, DictConfig({
    'demonstration_names': [],
    'demonstration_regex': None,
    'session_name': None,
    'max_demos': -1
}), demo_type)

# print(list(glob(demonstrations_dir + '/*/*')))

for demonstration_dir in get_demonstration_iterator('demonstration'):
    print(demonstration_dir)