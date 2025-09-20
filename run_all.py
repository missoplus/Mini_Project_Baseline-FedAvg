import os, sys, time, subprocess, signal

ADDR = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
ROUNDS = int(os.getenv("ROUNDS", "3"))
EPOCHS = os.getenv("EPOCHS", "1")
BATCH_SIZE = os.getenv("BATCH_SIZE", "64")

PY = sys.executable
procs = []

def launch(cmd, env=None):
    env = {**os.environ, **(env or {})}
    return subprocess.Popen(cmd, env=env)

try:
    # Server
    print(f"[runner] starting server on {ADDR}")
    server_cmd = [PY, "server.py"]
    srv = launch(server_cmd, env={"SERVER_ADDR": ADDR, "NUM_CLIENTS": str(NUM_CLIENTS), "ROUNDS": str(ROUNDS)})
    procs.append(srv)
    time.sleep(3)

    # Clients
    for cid in range(NUM_CLIENTS):
        print(f"[runner] starting client {cid}")
        cli_env = {"SERVER_ADDR": ADDR, "CLIENT_ID": str(cid), "NUM_CLIENTS": str(NUM_CLIENTS), "EPOCHS": EPOCHS, "BATCH_SIZE": BATCH_SIZE}
        p = launch([PY, "client.py"], env=cli_env)
        procs.append(p)
        time.sleep(1)

    for p in procs:
        p.wait()
except KeyboardInterrupt:
    for p in procs:
        p.terminate()
finally:
    print("[runner] done.")
