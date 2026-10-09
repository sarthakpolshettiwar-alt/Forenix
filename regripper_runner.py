import argparse
import subprocess
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RIP_PATH = os.path.join(BASE_DIR, "tools", "regripper", "rip.exe")

def run_regripper(hive_path, plugin, rip_path=None):
    env_rip_path = os.environ.get('REGRIPPER_PATH')
    if env_rip_path:
        rip_path = env_rip_path
    elif rip_path is None:
        rip_path = DEFAULT_RIP_PATH
    elif not os.path.isabs(rip_path):
        # If relative path passed, try current cwd first, then relative to BASE_DIR
        if not os.path.exists(rip_path):
            candidate = os.path.join(BASE_DIR, rip_path)
            if os.path.exists(candidate):
                rip_path = candidate

    hive_path = os.path.abspath(hive_path)
    if not os.path.exists(hive_path):
        raise FileNotFoundError(f"Registry hive not found: {hive_path}")
    
    rip_path = os.path.abspath(rip_path)
    if not os.path.exists(rip_path):
        raise FileNotFoundError(f"RegRipper executable not found: {rip_path}")

    cmd = [rip_path, "-r", hive_path, "-p", plugin]
    rip_dir = os.path.dirname(rip_path)
    
    try:
        # Run RegRipper and capture output, executing in RegRipper directory so plugins are found
        result = subprocess.run(cmd, cwd=rip_dir, capture_output=True, text=True, encoding='utf-8', errors='replace', check=False, timeout=120)
        
        # rip.exe might return non-zero exit codes even on success depending on the plugin, 
        # but we should check if there's any critical error output.
        if result.returncode != 0 and not result.stdout.strip():
            raise RuntimeError(f"RegRipper failed with exit code {result.returncode}.\nStderr: {result.stderr}")
            
        return result.stdout
    except subprocess.TimeoutExpired:
        raise TimeoutError("RegRipper execution timed out (exceeded 120s limit).")
    except subprocess.SubprocessError as e:
        raise RuntimeError(f"Error executing RegRipper: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RegRipper plugins on a registry hive.")
    parser.add_argument("-r", "--hive", required=True, help="Path to the registry hive")
    parser.add_argument("-p", "--plugin", required=True, help="RegRipper plugin name (e.g., usbstor)")
    
    args = parser.parse_args()
    
    try:
        output = run_regripper(args.hive, args.plugin)
        print(output)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
