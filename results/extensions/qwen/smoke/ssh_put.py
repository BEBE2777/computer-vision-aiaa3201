"""Upload a local file to the course GPU box via SFTP. Password from env GPU_PASS.
Usage: GPU_PASS=xxx python ssh_put.py <local_path> <remote_path>
"""
import os, sys, paramiko

HOST = os.environ.get("COURSE_SERVER_HOST")
PORT = int(os.environ.get("COURSE_SERVER_PORT", "10084"))
USER = os.environ.get("COURSE_SERVER_USER")
if not HOST or not USER:
    raise SystemExit("Set COURSE_SERVER_HOST and COURSE_SERVER_USER")
local, remote = sys.argv[1], sys.argv[2]
password = os.environ.get("GPU_PASS")
if not password:
    raise SystemExit("GPU_PASS env var not set")

client = paramiko.SSHClient()
client.load_system_host_keys()
client.set_missing_host_key_policy(paramiko.RejectPolicy())
client.connect(HOST, port=PORT, username=USER, password=password,
               timeout=20, allow_agent=False, look_for_keys=False)
sftp = client.open_sftp()
sftp.put(local, remote)
print(f"uploaded {local} -> {remote} ({os.path.getsize(local)} bytes)")
sftp.close()
client.close()
