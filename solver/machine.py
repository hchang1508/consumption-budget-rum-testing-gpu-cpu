"""What this machine can run: an NVIDIA GPU through CuPy, and Gurobi. Detection creates no CUDA context (it asks
nvidia-smi and only imports CuPy), so asking does not occupy the GPU."""
import functools
import shutil
import subprocess


@functools.lru_cache(maxsize=None)
def gpu():
    """{"name", "memory_mib"} of GPU 0, or None."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        line = out.stdout.strip().splitlines()[0]
        name, mem = [x.strip() for x in line.split(",")]
        import cupy  # noqa: F401  (import only: no CUDA context yet)
        return {"name": name, "memory_mib": int(float(mem))}
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def gurobi():
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


def describe():
    g = gpu()
    return (f"GPU: {g['name']} ({g['memory_mib']:,} MiB)" if g else "GPU: none") + \
        f"; Gurobi: {'yes' if gurobi() else 'no'}"
