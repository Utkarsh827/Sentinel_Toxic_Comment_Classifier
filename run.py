"""One-command setup and launch. No global package installation."""
from pathlib import Path
import os, sys, subprocess, venv, webbrowser, threading, urllib.request, time, socket
ROOT = Path(__file__).resolve().parent
ENV = ROOT / '.venv'
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')

def main():
    os.chdir(ROOT)
    if not ((3, 11) <= sys.version_info[:2] <= (3, 13)):
        raise SystemExit('Please install 64-bit Python 3.13 (or 3.12), then run START_WINDOWS.bat again.')
    if not PYTHON.is_file():
        print('Creating local virtual environment...', flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    check = 'import streamlit, plotly, pandas, numpy, scipy, sklearn, joblib, tzdata; from importlib.metadata import version; from packaging.version import Version as V; assert V("1.55") <= V(streamlit.__version__) < V("2"); assert V("6.5") <= V(plotly.__version__) < V("7"); assert (pandas.__version__,numpy.__version__,scipy.__version__,sklearn.__version__,joblib.__version__)==("2.2.3","2.3.5","1.17.0","1.8.0","1.5.3")'
    if subprocess.run([str(PYTHON), '-c', check], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        print('Installing dependencies (internet needed on the first run)...', flush=True)
        subprocess.check_call([str(PYTHON), '-m', 'pip', 'install', '-r', str(ROOT/'requirements.txt')])
    subprocess.check_call([str(PYTHON), str(ROOT/'scripts/verify_model.py')])
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1',8501)); port=8501
        except OSError:
            sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    print(f'Open {url} in your browser. Press Ctrl+C to stop.', flush=True)
    def open_when_ready():
        for _ in range(80):
            try:
                with urllib.request.urlopen(url+'/_stcore/health', timeout=1) as response:
                    if response.status == 200:
                        webbrowser.open(url); return
            except OSError:
                time.sleep(.5)
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        return subprocess.call([str(PYTHON), '-m', 'streamlit', 'run', str(ROOT/'app.py'), '--server.port', str(port), '--server.address', '127.0.0.1'])
    except KeyboardInterrupt:
        return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        print('Setup or model verification failed. Check the messages above, your internet connection, and Python version.', file=sys.stderr)
        sys.exit(exc.returncode or 1)
