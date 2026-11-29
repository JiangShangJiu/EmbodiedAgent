# Third-party dependencies

`pddlstream/` is intentionally not committed (it is an upstream clone with its
own git history and a built Fast Downward).  The code expects:

```bash
git clone https://github.com/caelan/pddlstream.git third_party/pddlstream
cd third_party/pddlstream
git checkout 2c7d6f5
# build the bundled Fast Downward once:
python3 downward/build.py release
```

`planning/tamp/pddlstream_bridge.py` injects `third_party/pddlstream` into
`sys.path`; a pip install is not required.  `planning/symbolic/reachability.py`
invokes `third_party/pddlstream/downward/fast-downward.py`.

Pin recorded by the M2–M5 work: commit `2c7d6f5` (2023-03-10).
