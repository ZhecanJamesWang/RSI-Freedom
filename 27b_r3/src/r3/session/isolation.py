"""Start a numerical Python worker in private Linux namespaces and a read-only root."""
import ctypes
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys

PYTHON = Path(sys.executable).absolute()
ROOT = Path("/var/tmp")  # replaced by tmpfs only after entering a private mount namespace
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": "/workspace",
       "TMPDIR": "/workspace", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8",
       "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
# mount(2), prctl(2), and capabilities(7) constants from linux UAPI headers.
RDONLY, NOSUID, NODEV, NOEXEC = 1, 2, 4, 8
REMOUNT, BIND, REC, PRIVATE = 32, 4096, 16384, 1 << 18


def worker_python(python):
    """Keep the interpreter path for virtual-environment discovery."""
    path = Path(python)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Python must be an absolute interpreter path")
    target = path.resolve(strict=True)
    if not target.is_file() or not os.access(target, os.X_OK):
        raise ValueError("Python must resolve to an executable")
    return path


def launch_worker(worker_script: Path, input_dir: Path, output_cap: int, *, python=None) -> subprocess.Popen:
    from .protocol import OUTPUT_CAP
    if not 0 < output_cap <= OUTPUT_CAP:
        raise ValueError("unexpected output cap")
    script, public = worker_script.resolve(strict=True), input_dir.resolve(strict=True)
    if sys.platform != "linux" or not (unshare := shutil.which("unshare")):
        raise RuntimeError("isolated editing sessions require Linux and util-linux unshare")
    interpreter = worker_python(PYTHON if python is None else python)
    cmd = [unshare, "--user", "--map-root-user", "--mount", "--net", "--pid",
           "--ipc", "--uts", "--fork", "--kill-child=KILL", "--propagation", "private",
           str(interpreter), "-I", str(Path(__file__).resolve()), str(script), str(public), str(output_cap)]
    if python is not None:
        cmd.append(str(interpreter))
    group_options = {"extra_groups": []} if os.geteuid() == 0 else {}
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=ENV,
                            close_fds=True, start_new_session=True, **group_options)


def checked(rc, operation):
    if rc < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{operation}: {os.strerror(code)}")


def mount(libc, source, target, fs=None, flags=0, data=None):
    def raw(value):
        return os.fsencode(value) if value is not None else None
    checked(libc.mount(raw(source), raw(target), raw(fs), ctypes.c_ulong(flags), raw(data)),
            f"mount {source} at {target}")


def runtime_binds(python=PYTHON):
    import sysconfig
    from site import getsitepackages

    # Only the numerical packages and their import-time dependencies are visible.
    allowed = {"torch", "torchgen", "numpy", "numpy.libs", "scipy", "scipy.libs", "nvidia",
               "cuda", "triton", "filelock", "fsspec", "jinja2", "markupsafe", "networkx",
               "sympy", "mpmath", "typing_extensions.py", "packaging", "functorch"}
    files = {python, python.parent.parent / "pyvenv.cfg", Path(sys._base_executable),
             Path("/etc/ld.so.cache"), Path("/dev/null"), Path("/dev/urandom")}
    # Preserve the runtime loader and its libraries without exposing all system programs.
    multiarch = sysconfig.get_config_var("MULTIARCH")
    if multiarch:
        for base in [Path("/usr/lib"), Path("/lib")]:
            files.add(base / multiarch)
    files.update(Path("/lib64").glob("ld-linux*.so.*"))
    files.update(Path(sysconfig.get_config_var("LIBDIR")).glob("libpython*.so*"))
    # Bind the stdlib's immediate children, omitting third-party install directories.
    for key in ["stdlib", "platstdlib"]:
        directory = Path(sysconfig.get_path(key))
        if directory.is_dir():
            files.update(p for p in directory.iterdir() if p.name not in {
                "site-packages", "dist-packages", "__pycache__"})
    for s in getsitepackages():
        if not Path(s).is_dir():
            continue
        for path in Path(s).iterdir():
            dist = path.name.split("-")[0].lower()
            if path.name in allowed or (path.name.endswith(".dist-info") and dist in allowed):
                files.add(path)
    roots = {p for p in files if p.exists()}
    return sorted(p for p in roots if not any(parent in roots for parent in p.parents))


def readonly(libc, source, dest):
    if source.is_dir():
        dest.mkdir(parents=True, exist_ok=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch(exist_ok=True)
    # Keep library submounts together and restrict every mount in the cloned subtree.
    recursive = source.is_dir()
    mount(libc, source, dest, flags=BIND | (REC if recursive else 0))
    flags = RDONLY | NOSUID | (NOEXEC if str(source).startswith("/dev/") else NODEV)
    attrs = (ctypes.c_uint64 * 4)(flags, 0, 0, 0)  # struct mount_attr
    sc = ctypes.CDLL("libseccomp.so.2")
    number = sc.seccomp_syscall_resolve_name(b"mount_setattr")
    if number < 0:
        raise RuntimeError("libseccomp does not know mount_setattr")
    at_fdcwd, at_recursive = -100, 0x8000
    checked(libc.syscall(number, at_fdcwd, os.fsencode(dest),
                         at_recursive if recursive else 0, attrs, ctypes.sizeof(attrs)),
            f"mount_setattr {dest}")


def restrict_syscalls():
    # No sockets, new namespaces, subprocesses or new sessions. Numerical libraries may create
    # threads. Return ENOSYS for clone3 so glibc can use its established clone fallback.
    sc = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    sc.seccomp_init.argtypes = [ctypes.c_uint32]
    sc.seccomp_init.restype = ctypes.c_void_p
    sc.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sc.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                          ctypes.c_uint, ctypes.c_void_p]
    sc.seccomp_load.argtypes = [ctypes.c_void_p]
    sc.seccomp_release.argtypes = [ctypes.c_void_p]

    class Compare(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("mask", ctypes.c_uint64),
                    ("value", ctypes.c_uint64)]
    filt = sc.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not filt:
        raise MemoryError("seccomp_init")
    try:
        for name in ("socket", "socketpair", "io_uring_setup", "io_uring_enter",
                     "io_uring_register", "unshare", "setns", "clone3", "clone", "fork",
                     "vfork", "setsid", "setpgid", "ptrace", "process_vm_readv",
                     "process_vm_writev", "bpf", "perf_event_open", "keyctl", "add_key",
                     "request_key", "open_by_handle_at"):
            nr = sc.seccomp_syscall_resolve_name(name.encode())
            if nr == -1:
                raise RuntimeError(f"libseccomp does not recognize {name}")
            code = errno.ENOSYS if name == "clone3" else errno.EPERM
            condition = Compare(0, 7, 0x10000, 0) if name == "clone" else None
            rc = sc.seccomp_rule_add_array(filt, 0x50000 | code, nr, int(condition is not None),
                                           ctypes.byref(condition) if condition is not None else None)
            if rc:
                raise OSError(-rc, f"seccomp_rule_add {name}")
        rc = sc.seccomp_load(filt)
        if rc:
            raise OSError(-rc, "seccomp_load")
    finally:
        sc.seccomp_release(filt)


def _supplementary_groups_isolated(bound_paths):
    """Verify no host supplementary groups can grant access inside the jail."""
    import stat

    groups = os.getgroups()
    if not groups:
        return True
    try:
        setgroups = Path("/proc/self/setgroups").read_text(encoding="utf-8").strip()
        gid_lines = [line.split() for line in Path("/proc/self/gid_map").read_text(encoding="utf-8").splitlines() if line.strip()]
        overflow = int(Path("/proc/sys/kernel/overflowgid").read_text(encoding="utf-8").strip())
    except OSError:
        return False
    # Non-root `unshare --user --map-root-user` locks setgroups to "deny" and maps only gid 0 -> host egid.
    # Because Linux still checks inherited kernel supplementary GIDs on open(), additionally verify that
    # every bind-mounted source is owned by the caller (uid 0) or world-readable, never group-only.
    single_zero_map = len(gid_lines) == 1 and gid_lines[0][0] == "0" and gid_lines[0][2] == "1"
    if not (setgroups == "deny" and single_zero_map and set(groups) <= {0, overflow}):
        return False
    for path in bound_paths:
        try:
            st = path.stat()
        except OSError:
            return False
        if st.st_uid == 0:
            continue
        needed = (stat.S_IROTH | stat.S_IXOTH) if stat.S_ISDIR(st.st_mode) else stat.S_IROTH
        if (st.st_mode & needed) != needed:
            return False
    return True


def setup(script, public, cap, python=PYTHON):
    import resource
    if os.getpid() != 1 or os.getppid() != 0:
        raise RuntimeError("expected sole init process")
    libc = ctypes.CDLL(None, use_errno=True)
    if any(p.is_relative_to(ROOT) for p in [script, public]):
        raise ValueError("worker inputs cannot be below the jail mount point")
    sources = runtime_binds(python)
    if not _supplementary_groups_isolated([script, public, *sources]):
        raise RuntimeError("supplementary groups could grant access to non-world-readable bind mounts")
    max_cap = int(Path("/proc/sys/kernel/cap_last_cap").read_text())
    mount(libc, None, "/", flags=PRIVATE | REC)
    mount(libc, "tmpfs", ROOT, "tmpfs", NOSUID | NODEV, "size=32M,nr_inodes=4096,mode=755")
    for source in sources:
        readonly(libc, source, ROOT / source.relative_to("/"))
    readonly(libc, script, ROOT / "worker.py")
    readonly(libc, public, ROOT / "input")
    work = ROOT / "workspace"
    work.mkdir()
    mount(libc, "tmpfs", work, "tmpfs", NOSUID | NODEV | NOEXEC,
          "size=64M,nr_inodes=2048,mode=700")
    (ROOT / "tmp").symlink_to("/workspace")
    (ROOT / "dev/shm").symlink_to("/workspace")
    mount(libc, None, ROOT, flags=REMOUNT | RDONLY | NOSUID | NODEV)
    # Drop every capability from the exec bounding set, then drop the current process's sets.
    checked(libc.prctl(38, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
    for c in range(max_cap + 1):
        checked(libc.prctl(24, c, 0, 0, 0), "PR_CAPBSET_DROP")
    checked(libc.prctl(47, 4, 0, 0, 0), "PR_CAP_AMBIENT_CLEAR_ALL")
    os.chroot(ROOT)
    os.chdir("/workspace")
    hdr = (ctypes.c_uint32 * 2)(0x20080522, 0)
    zeros = (ctypes.c_uint32 * 6)()
    checked(libc.capset(hdr, zeros), "capset")
    if libc.prctl(39, 0, 0, 0, 0) != 1 or any(libc.prctl(23, c, 0, 0, 0) != 0
                                                for c in range(max_cap + 1)):
        raise RuntimeError("no-new-privileges or capability drop did not hold")
    restrict_syscalls()
    os.closerange(3, int(os.sysconf("SC_OPEN_MAX")))
    for which, limit in [(resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 128),
                         (resource.RLIMIT_FSIZE, 32 << 20), (resource.RLIMIT_AS, 16 << 30)]:
        resource.setrlimit(which, (limit, limit))
    os.execve(python, [str(python), "-I", "/worker.py", "/input", cap], ENV)


if __name__ == "__main__":
    interpreter = worker_python(sys.argv[4]) if len(sys.argv) > 4 else PYTHON
    setup(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], interpreter)
