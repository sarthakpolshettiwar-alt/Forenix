import os
import sys
import subprocess

def main():
    if len(sys.argv) < 2:
        print("Usage: python launch_detached.py <script_to_run> [args...]")
        sys.exit(1)
        
    script_path = os.path.abspath(sys.argv[1])
    cmd = [r"C:\envs\forenix_gpu\Scripts\python.exe", "-u", script_path] + sys.argv[2:]
    cwd = r"C:\Users\Sarthak\OneDrive\Desktop\Forenix"
    print("Launching detached:", cmd)
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    )
    print("Launched detached PID:", p.pid)

if __name__ == "__main__":
    main()
