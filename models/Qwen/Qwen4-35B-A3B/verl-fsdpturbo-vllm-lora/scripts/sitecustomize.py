import sys, os
from importlib.machinery import PathFinder
class LocalVerl:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        if fullname=="verl":
            return PathFinder.find_spec(fullname,[os.environ["Q4_VERL_ROOT"]])
        if fullname.startswith("verl."):
            return PathFinder.find_spec(fullname,path)
if os.getenv("Q4_RANK"):
    sys.meta_path.insert(0, LocalVerl)
