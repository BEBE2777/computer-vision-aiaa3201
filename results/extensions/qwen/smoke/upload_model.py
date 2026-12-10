"""Stream-upload the local Qwen2-VL-2B model dir to the GPU box via tar over SSH stdin.
Password from env GPU_PASS. Resumes not supported; run once.
"""
import os, io, tarfile, paramiko, time, sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: python upload_model.py <local_model_directory>")
LOCAL = sys.argv[1]
REMOTE_PARENT = os.environ.get("QWEN_WORK_DIR", "qwen_work")
HOST = os.environ.get("COURSE_SERVER_HOST")
PORT = int(os.environ.get("COURSE_SERVER_PORT", "10084"))
USER = os.environ.get("COURSE_SERVER_USER")
if not HOST or not USER:
    raise SystemExit("Set COURSE_SERVER_HOST and COURSE_SERVER_USER")

t0 = time.time()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    tf.add(LOCAL, arcname="qwen2vl2b_local")
print(f"packed {buf.tell()/1e6:.0f} MB in {time.time()-t0:.0f}s; uploading...", flush=True)
buf.seek(0)

c = paramiko.SSHClient()
c.load_system_host_keys()
c.set_missing_host_key_policy(paramiko.RejectPolicy())
c.connect(HOST, port=PORT, username=USER, password=os.environ["GPU_PASS"],
          timeout=30, allow_agent=False, look_for_keys=False)
cmd = f"mkdir -p {REMOTE_PARENT} && tar -xz -C {REMOTE_PARENT}"
stdin, stdout, stderr = c.exec_command(cmd, timeout=600)
data = buf.getvalue()
# write in chunks to avoid blocking
for i in range(0, len(data), 1 << 20):
    stdin.write(data[i:i + (1 << 20)])
stdin.channel.shutdown_write()
rc = stdout.channel.recv_exit_status()
err = stderr.read().decode("utf-8", "replace")
print("upload rc", rc, "elapsed", round(time.time()-t0, 1), "s")
if err.strip(): print("stderr:", err[:500])
stdin2, stdout2, _ = c.exec_command(f"du -sh {REMOTE_PARENT}/qwen2vl2b_local")
print(stdout2.read().decode().strip())
c.close()
