"""Upload a local file to the cloud host via plink (scp not needed on server side)."""
import base64
import subprocess
import sys

HOST = "hb01-ssh.gpuhome.cc"
PORT = "30301"
USER = "root"
PW = "rkpm5z1t"
HOSTKEY = "SHA256:+IZMFu9Xx6FSAhvQhtvZ3MpV70v2d+XNWcequAbsp+c"
PLINK = "C:/Program Files/PuTTY/plink.exe"


def run(remote_cmd: str, stdin: bytes | None = None) -> int:
    cmd = [PLINK, "-hostkey", HOSTKEY, "-batch", "-ssh", f"{USER}@{HOST}", "-P", PORT, "-pw", PW, remote_cmd]
    p = subprocess.run(cmd, input=stdin, capture_output=True)
    sys.stdout.write(p.stdout.decode(errors="replace"))
    sys.stderr.write(p.stderr.decode(errors="replace"))
    return p.returncode


if __name__ == "__main__":
    local, remote = sys.argv[1], sys.argv[2]
    with open(local, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    # write in chunks to avoid argument-length limits
    # base64 payload passed on stdin to a remote decode, avoiding shell quoting and MSYS path mangling
    payload = f"base64 -d > '{remote}' && wc -c '{remote}' && head -c 60 '{remote}'\n"
    run("mkdir -p '%s' && %s" % (remote.rsplit("/", 1)[0], payload), stdin=(data + "\n").encode())
