"""H-K5 GPU process observations and three-valued memory decisions."""
import os
from pathlib import Path
import subprocess
import threading
import time


def all_pass(values):
    """False dominates missing evidence. Empty evidence cannot pass."""
    values = list(values)
    if any(v is not None and not v for v in values):
        return False
    return True if values and None not in values else None


def task_counts(values):
    states = list(values)
    known = sum(bool(v) for v in states if v is not None)
    unknown = states.count(None)
    return dict(tasks_passing=None if unknown else known, tasks_confirmed=known,
                tasks_unknown=unknown, all_tasks_pass=all_pass(states))


def trace_summary(trace, bounds=None):
    """A discrete trace can disprove a process peak limit, never certify it."""
    samples = trace.get('samples', [])
    if bounds is not None:
        first, last = bounds
        samples = samples[first:last+1] if 0 <= first <= last < len(samples) else []
    pid, gpu = trace.get('pid'), trace.get('gpu_uuid')
    values = [s['bytes'] for s in samples if pid and gpu and s['pid'] == pid
              and s['gpu_uuid'] == gpu and type(s['bytes']) is int and s['bytes'] >= 0]
    gaps = [b['time_ns'] - a['time_ns'] for a, b in zip(samples, samples[1:])]
    interval = trace.get('interval_ns', 0)
    # Require an interior observation, not just snapshots at the boundaries.
    complete = (len(values) == len(samples) >= 3 and interval > 0
                and all(0 < gap <= 2*interval for gap in gaps))
    return dict(sampled_max_bytes=max(values, default=None), valid_samples=len(values),
                missing_samples=len(samples)-len(values), max_gap_ns=max(gaps, default=None),
                mean_interval_ns=sum(gaps)/len(gaps) if gaps else None,
                late_intervals=sum(gap > 2*interval for gap in gaps),
                polling_complete=complete)


def memory_status(worker, metric, ram_mib, gpu_mib):
    """One traffic profile including loading, or the whole worker for allocations."""
    rows = worker['metrics'] if metric is None else [metric]
    ram = all_pass(m['rss_peak_bytes'] <= ram_mib*1024**2 for m in rows)
    if worker['backend'] == 'cpu':
        return dict(ram_pass=ram, memory_pass=ram)
    trace = worker.get('gpu_memory') or {}
    windows = [trace_summary(trace, [0, trace.get('loaded_index', -1)])]
    if metric is None:
        windows.append(trace_summary(trace))
    for row in rows:
        if 'gpu_warmup_range' in row:
            windows.append(trace_summary(trace, row['gpu_warmup_range']))
        windows.append(trace_summary(trace, row.get('gpu_sample_range', [0, -1])))
    observed = max((w['sampled_max_bytes'] for w in windows
                    if w['sampled_max_bytes'] is not None), default=None)
    exceeded = observed is not None and observed > gpu_mib*1024**2
    sampled = True if rows and all(w['polling_complete'] for w in windows) else None
    peak = False if exceeded else None
    return dict(ram_pass=ram, gpu_process_sampled_max_bytes=observed,
                gpu_sampled_max_pass=False if exceeded else sampled, gpu_peak_pass=peak,
                memory_pass=all_pass([ram, peak]))


def host_pid():
    """Only trust NSpid when procfs exposes the initial Linux PID namespace."""
    try:
        # Linux PROC_PID_INIT_INO. A container-local PID can name another host process.
        if os.stat('/proc/1/ns/pid').st_ino != 0xEFFFFFFC:
            return None
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('NSpid:'):
                ids = list(map(int, line.split()[1:]))
                if ids and ids[0] > 0 and ids[-1] == os.getpid():
                    return ids[0]
    except (OSError, ValueError):
        pass
    return None


def _query(option, *args):
    return subprocess.check_output(['nvidia-smi', option, *args, '--format=csv,noheader,nounits'],
                                   text=True, timeout=2).strip()


def process_bytes(pid, gpu_uuid):
    if not pid or not gpu_uuid:
        return None
    rows = _query('--query-compute-apps=gpu_uuid,pid,used_memory').splitlines()
    matches = []
    for row in rows:
        uuid, owner, mib = map(str.strip, row.split(','))
        if uuid == gpu_uuid and owner == str(pid):
            matches.append(int(mib)*1024**2)
    return matches[0] if len(matches) == 1 and matches[0] >= 0 else None


class GpuMonitor:
    """Poll during loading, warm-up and requests. Keep raw monotonic timestamps."""
    def __init__(self, device, interval_ms):
        if type(interval_ms) is not int or interval_ms <= 0:
            raise ValueError('bank_gpu_poll_ms must be a positive integer')
        bus_id = None
        try:
            bus_id = device.pci_bus_id
            uuid = _query('--query-gpu=uuid', '--id='+bus_id)
            if not uuid.startswith('GPU-') or len(uuid.splitlines()) != 1:
                uuid = None
        except (OSError, subprocess.SubprocessError, AttributeError, RuntimeError):
            uuid = None
        self.trace = dict(pid=host_pid(), worker_pid=os.getpid(), gpu_uuid=uuid,
                          pci_bus_id=bus_id, interval_ns=interval_ms*10**6,
                          max_allowed_gap_ns=2*interval_ms*10**6,
                          samples=[], source='nvidia-smi compute process, MiB',
                          scope='before model load through final request; discrete observations')
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def mark(self):
        with self.lock:
            pid, gpu = self.trace['pid'], self.trace['gpu_uuid']
            try:
                value = process_bytes(pid, gpu)
            except (OSError, subprocess.SubprocessError, ValueError):
                value = None
            self.trace['samples'].append(dict(pid=pid, gpu_uuid=gpu, bytes=value,
                                              time_ns=time.monotonic_ns()))
            return len(self.trace['samples'])-1

    def _run(self):
        interval = self.trace['interval_ns']/1e9
        while not self.stop.wait(interval):
            self.mark()

    def __enter__(self):
        self.mark()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.mark()
        self.trace.update(trace_summary(self.trace))
