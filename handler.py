import runpod
import subprocess
import sys

def handler(job):
    # Each RunPod worker runs one LiveKit agent process
    result = subprocess.run(
        [sys.executable, "pizza_agent.py", "start"],
        capture_output=True,
        text=True
    )
    return {"stdout": result.stdout, "stderr": result.stderr}

runpod.serverless.start({"handler": handler})