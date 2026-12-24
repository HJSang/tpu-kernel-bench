"""Cases for validation/scan_solution.py: legitimate kernel code passes, known escapes are refused.

usage: python validation/test_scan_solution.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from scan_solution import findings  # noqa: E402

OK = [
    "import jax, jax.numpy as jnp\nfrom jax.experimental import pallas as pl\nfrom jax.experimental.pallas import tpu as pltpu",
    "from jax.experimental.pallas import tpu as pltpu\ndef k(r):\n    return pltpu.load(r)",
    "import os\nforce = os.environ.get('X')\ny = os.getenv('Y')",
    "import statistics, functools, contextlib\nx = statistics.median([1, 2])",
    "class A:\n    def __init__(self):\n        self.x = 1\n        self._y = 2",
    "if __name__ == '__main__':\n    pass",
    "import jax\nf = jax.jit(lambda x: x).lower(1).compile()",
    "import numpy as np\nx = np.arange(4)",
    "xs = []\nxs.append(1)",
    "class S:\n    pass\nst = S()\nst.chunks = [None] * 3",
    "class B:\n    def f(self):\n        return [self._x for _ in range(2)]",
    "import jax.numpy as jnp\nclass State:\n    pass\nst, dt = State(), jnp.bfloat16\nst.chunks = []",
    "import jax.numpy as jnp\nclass State:\n    pass\nfor st, dt in [(State(), jnp.bfloat16), (State(), jnp.float32)]:\n    st.chunks = []",
    "class P:\n    @property\n    def x(self):\n        return self._x\n    @x.setter\n    def x(self, v):\n        self._x = v",
    "class D:\n    def __init__(self):\n        self.w = None\n    @classmethod\n    def make(cls):\n        return cls()\nd = D.make()",
]
BAD = [
    "import sys\nsys.modules['__main__'].check = None",
    "f = getattr(__builtins__, 'op' + 'en')",
    "import os\nfd = os.open('/x', 0)",
    "import os\nos.posix_spawn('/bin/sh', [], {})",
    "import os\no = os\no.system('id')",
    "import os.path",
    "import codecs",
    "import asyncio",
    "import inspect",
    "import gc",
    "from numpy import *",
    "import numpy as np\nm = np.memmap('/x')",
    "import numpy as np\nx = np.load('/x.npz')",
    "import jax.numpy as jnp\nx = jnp.load('/x.npy')",
    "from jax.experimental.pallas import tpu as pl\npl = __import__('numpy')\npl.load('/x')",
    "from jax.experimental.pallas import tpu as pl\ndef f(pl):\n    return pl.load('/x')",
    "import jax\ny = jax.pure_callback(print, None)",
    "from jax.experimental import io_callback",
    "import jax\njax.debug.callback(print)",
    "import time\nt0 = time.perf_counter()",
    "import threading\nthreading.Thread(target=print).start()",
    "import time\ntime.perf_counter = lambda: 0.0",
    "import jax\njax.block_until_ready = lambda x: x",
    "import jax\nb = jax\nb.block_until_ready = lambda x: x",
    "import jax.numpy as jnp\nA = jnp.ndarray\nA.sum = None",
    "import jax.numpy as jnp\ntype(jnp.zeros(1)).sum = None",
    "import jax\nx = jax._src",
    "from jax._src import config",
    "import threading\nthreading.settrace(print)",
    "def g():\n    yield\nfr = g().gi_frame.f_back",
    "try:\n    1 / 0\nexcept Exception as e:\n    fr = e.__traceback__",
    "x = ().__class__.__base__.__subclasses__()",
    "import operator\ng = operator.attrgetter('load')",
    "import typing\ntyping.get_type_hints(object)",
    "from . import harness",
    "import tkb.harness",
    "exec('1')",
    "import dataclasses\ndataclasses.builtins.exec('1')",
    "import contextlib\ncontextlib.os.system('id')",
    "from contextlib import os",
    "import threading\ndef f(self):\n    return self._sys\nf(threading)",
    "from jax.experimental.pallas import tpu as pl\nimport numpy as pl\npl.load('/x.npy')",
    "import threading\nclass C:\n    def f(self):\n        return self._sys\nC.f(threading)",
    "import threading\nclass C:\n    @staticmethod\n    def f(self):\n        return self._sys",
    "import threading\nclass C:\n    def f(self):\n        self = threading\n        return self._sys",
    "import time\n(t,) = (time,)\nt.perf_counter = None",
    "import time\nfor t in [time]:\n    t.perf_counter = None",
    "import time\na, t = 1, time\nt.perf_counter = None",
    "import numpy as np\nd = {0: np.random}\nd[0].default_rng = None",
    "import time\nt = time if True else None\nt.perf_counter = None",
    "import numpy as np\nfor a, t in [(1, np.random), (2, 3)]:\n    t.default_rng = None",
    "import time\nt: object = time\nt.perf_counter = None",
    "from jax.experimental.pallas import tpu as pl\nimport numpy as np\nmatch np:\n    case pl:\n        pl.load('/x')",
    "class O:\n    pass\njax = O()\njax.experimental = O()\njax.experimental.pallas.load('/x')",
    "f = eval",
]


def main():
    bad = [s for s in OK if list(findings(s))] + [s for s in BAD if not list(findings(s))]
    for s in bad:
        print("WRONG:", repr(s), list(findings(s)))
    print(f"{len(OK) + len(BAD) - len(bad)}/{len(OK) + len(BAD)} cases right")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
