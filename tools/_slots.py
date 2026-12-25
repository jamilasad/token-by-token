"""A tiny cross-process semaphore. Several authors (or agents) may run the build and check
tools at the same time on one laptop; this keeps the number of heavy jobs bounded."""
import contextlib, fcntl, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.contextmanager
def slot(name, n=2):
    d = os.path.join(ROOT, 'tools', '.locks')
    os.makedirs(d, exist_ok=True)
    while True:
        for i in range(n):
            f = open(os.path.join(d, '%s%d' % (name, i)), 'w')
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(0.4)
