"""Best-effort, bounded CLI output independent of terminal consumer speed.

Only training CLI commands install these process-global stream/FD redirects.
Each destination has a separate disposable drain process: a reader continually
accepts bounded lines while its writer may block in the destination. Backlogs
retain the newest lines. Durable run files, not this lossy stream, are the
complete observation/result contract.
"""
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

MAX_LINE_BYTES = 65536
MAX_PENDING_LINES = 16
CLOSE_SECONDS = 1.0
# A run whose snapshot metrics are all manual repeats its reminder on the first
# printed progress line and every Nth one after it, never on every update.
REMINDER_EVERY_PROGRESS_LINES = 10


def human_duration(seconds):
    """Bounded, human training duration: '45s', '12m 05s' or '1h 23m'."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        return None
    total = int(seconds)
    if total < 60:
        return f'{total}s'
    if total < 3600:
        return f'{total // 60}m {total % 60:02d}s'
    return f'{total // 3600}h {total % 3600 // 60:02d}m'


def _progress_details(event):
    """Throughput, training time and samples seen, each only when published."""
    rate = event.get('steps_per_second')
    if type(rate) in (int, float) and math.isfinite(rate) and rate >= 0:
        yield f'{rate:.1f} steps/s' if rate >= 1 else f'{rate:.3g} steps/s'
    elapsed = human_duration(event.get('training_seconds'))
    if elapsed is not None:
        yield elapsed
    samples = event.get('samples_seen')
    if type(samples) is int and samples >= 0:
        yield f'{samples:,} samples'


def _put_latest(pending, value):
    try:
        pending.put_nowait(value)
        return False
    except queue.Full:
        try:
            pending.get_nowait()
        except queue.Empty:
            pass
        while True:
            try:
                pending.put_nowait(value)
                return True
            except queue.Full:
                try:
                    pending.get_nowait()
                except queue.Empty:
                    pass


def _write_all(fd, data):
    while data:
        written = os.write(fd, data)
        if written <= 0:
            raise BrokenPipeError('Output pipe closed')
        data = data[written:]


def _drain(parent_pid):
    """Child reader never waits for its destination writer or a full queue."""
    pending = queue.Queue(MAX_PENDING_LINES)
    ended = threading.Event()

    def watch():
        # Opening the Windows process handle once also fences PID reuse.
        handle = None
        if os.name == 'nt':
            import ctypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            handle = kernel.OpenProcess(0x100000, False, parent_pid)
            if not handle:
                os._exit(0)
        while not ended.wait(0.1):
            alive = (kernel.WaitForSingleObject(handle, 0) == 258 if handle
                     else os.getppid() == parent_pid)
            if not alive:
                os._exit(0)
        # EOF must release a writer stuck in an unread destination too.
        time.sleep(CLOSE_SECONDS)
        os._exit(0)

    def read():
        partial = bytearray()
        oversize = False
        try:
            while True:
                chunk = os.read(0, MAX_LINE_BYTES)
                if not chunk:
                    break
                for piece in chunk.splitlines(keepends=True):
                    if not oversize:
                        if len(partial) + len(piece) <= MAX_LINE_BYTES:
                            partial.extend(piece)
                        else:
                            partial.clear()
                            oversize = True
                    if piece.endswith(b'\n'):
                        if not oversize:
                            _put_latest(pending, bytes(partial))
                        partial.clear()
                        oversize = False
            if partial and not oversize:
                _put_latest(pending, bytes(partial))
        except OSError:
            pass
        finally:
            # Preserve queued terminal output while bounding blocked writes.
            ended.set()

    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=read, daemon=True).start()
    try:
        while not (ended.is_set() and pending.empty()):
            try:
                line = pending.get(timeout=0.05)
            except queue.Empty:
                continue
            _write_all(1, line)
    except OSError:
        # The receiver continues until EOF or coordinator death; native writers
        # must not receive SIGPIPE just because the user's terminal disappeared.
        while not ended.wait(0.05):
            pass


class _Stream:
    encoding = 'utf-8'
    errors = 'replace'

    def __init__(self, original, fd):
        self.original, self.fd = original, fd
        self.pending = queue.Queue(MAX_PENDING_LINES)
        self.partial = ''
        self.oversize = False
        self.dropped_lines = 0
        self.closed = False
        self.lock = threading.Lock()
        self.process = self.feeder = None
        self.saved_fd = None
        try:
            descriptor = original.fileno()
        except (AttributeError, io.UnsupportedOperation):
            # Real in-memory capture streams cannot block on external I/O.
            if not (type(original) is io.StringIO or
                    isinstance(original, io.TextIOWrapper) and type(original.buffer) is io.BytesIO):
                raise ValueError('Training output requires a file descriptor or an in-memory text stream')
            self.memory = original
            return
        self.memory = None
        self.saved_fd = os.dup(fd)
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-m', 'hypergan.bounded_cli_output', '--drain', str(os.getpid())],
                stdin=subprocess.PIPE, stdout=descriptor, stderr=subprocess.DEVNULL,
                bufsize=0, close_fds=True,
                # Keep terminal-group stop signals on the coordinator so its
                # complete-boundary shutdown can still publish final output.
                start_new_session=os.name != 'nt')
            # Native libraries and spawned workers use the independently drained
            # pipe too. Python writes use the bounded queue below.
            os.dup2(self.process.stdin.fileno(), fd)
            self.feeder = threading.Thread(target=self._feed, daemon=True)
            self.feeder.start()
        except BaseException:
            self.close(time.monotonic())
            raise

    def _feed(self):
        try:
            while True:
                data = self.pending.get()
                if data is None:
                    return
                _write_all(self.process.stdin.fileno(), data)
        except (OSError, ValueError):
            pass

    def _line(self, text):
        encoded = text.encode('utf-8', errors='replace')
        if len(encoded) > MAX_LINE_BYTES:
            self.dropped_lines += 1
            return
        if self.memory is not None:
            self.memory.write(text)
        elif _put_latest(self.pending, encoded):
            self.dropped_lines += 1

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError('Output must be text')
        with self.lock:
            if self.closed:
                return len(text)
            for piece in text.splitlines(keepends=True):
                if not self.oversize:
                    # Reject oversized character strings before encoding, then
                    # bound the partial line by its actual UTF-8 size too.
                    if (len(self.partial) + len(piece) <= MAX_LINE_BYTES and
                            len(self.partial.encode('utf-8', errors='replace')) +
                            len(piece.encode('utf-8', errors='replace')) <= MAX_LINE_BYTES):
                        self.partial += piece
                    else:
                        self.partial = ''
                        self.oversize = True
                        self.dropped_lines += 1
                if piece.endswith('\n'):
                    if not self.oversize:
                        self._line(self.partial)
                    self.partial = ''
                    self.oversize = False
        return len(text)

    def flush(self):
        with self.lock:
            if not self.closed and self.partial:
                self._line(self.partial + '\n')
                self.partial = ''

    def isatty(self):
        return False

    def fileno(self):
        return self.fd

    def close(self, deadline):
        self.flush()
        self.closed = True
        if self.saved_fd is not None:
            os.dup2(self.saved_fd, self.fd)
            os.close(self.saved_fd)
            self.saved_fd = None
        if self.process is None:
            return
        if self.feeder is not None:
            # A sentinel follows queued data; if full, sacrifice oldest output.
            _put_latest(self.pending, None)
            self.feeder.join(max(0, deadline - time.monotonic()))
        if self.feeder is None or not self.feeder.is_alive():
            self.process.stdin.close()
        try:
            self.process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=1.0)
        # Killing a child closes its reader and releases any blocked raw write.
        if self.feeder is not None:
            self.feeder.join(1.0)
        self.process.stdin.close()


def _native_standard_streams():
    """Resolve only the owning C runtime's standard stdout/stderr streams.

    Never fflush(NULL): unrelated FILEs may target unrelated blocking devices.
    Custom native streams, separate CRTs and externally held FILE locks are
    not managed here.
    """
    import ctypes

    libraries = []
    if os.name == 'nt':
        modern = ctypes.CDLL('ucrtbase')
        modern.__acrt_iob_func.argtypes = [ctypes.c_uint]
        modern.__acrt_iob_func.restype = ctypes.c_void_p
        libraries.append((modern, [modern.__acrt_iob_func(index) for index in (1, 2)]))
    else:
        libc = ctypes.CDLL(None)
        names = ('__stdoutp', '__stderrp') if sys.platform == 'darwin' else ('stdout', 'stderr')
        libraries.append((libc, [ctypes.c_void_p.in_dll(libc, name).value for name in names]))
    for library, streams in libraries:
        if any(not stream for stream in streams):
            raise RuntimeError('Native stdout/stderr pointer is unavailable')
        library.fflush.argtypes = [ctypes.c_void_p]
        library.fflush.restype = ctypes.c_int
    return libraries


class _NativeStreams:
    def __init__(self):
        self.libraries = _native_standard_streams()

    def flush(self):
        for library, streams in self.libraries:
            for stream in streams:
                library.fflush(stream)


def _flush_cached_streams(originals):
    # Some dependencies cache the original objects (or sys.__stdout__) before
    # CLI redirection. Their buffers must not survive restoration of a full
    # terminal pipe. They still point at the independently drained FDs here.
    seen = set()
    for original in (*originals, sys.__stdout__, sys.__stderr__):
        if original is None or id(original) in seen:
            continue
        seen.add(id(original))
        try:
            original.flush()
        except (OSError, ValueError):
            # A disconnected/caller-closed stream is optional output as well.
            pass


class CLIProgress:
    """Exact internal sink type allowed to bypass arbitrary callback isolation."""
    def __init__(self, output):
        self.output = output
        self.progress_lines = 0

    def __call__(self, event):
        if getattr(self.output, "quiet", False) and not self.output.progress_json:
            return
        self.output.policy.refresh(self.output.stderr)
        if event.get('event') == 'train' and event['step'] % self.output.policy.every:
            return
        reminder = None
        if event.get('event') == 'train' and self.output.evaluation_reminder:
            if not self.progress_lines % REMINDER_EVERY_PROGRESS_LINES:
                reminder = self.output.evaluation_reminder
            self.progress_lines += 1
        if self.output.progress_json:
            # An added field only; existing progress keys and their meaning are unchanged.
            row = dict(event, evaluation_reminder=reminder) if reminder else event
            self.output.stdout.write(json.dumps(row, allow_nan=False) + '\n')
        elif event.get('event') == 'train':
            if event.get('total_steps'):
                step = event['step']
                total = event['total_steps']
                pct = (step / total * 100) if total else 0.0
                rate = event.get('steps_per_second')
                rate_str = f"{rate:.1f} it/s" if rate is not None else "-- it/s"
                remaining_steps = max(0, total - step)
                if rate and rate > 0 and remaining_steps > 0:
                    eta_secs = int(remaining_steps / rate)
                    eta_str = f"{eta_secs // 3600:02d}:{(eta_secs % 3600) // 60:02d}:{eta_secs % 60:02d}"
                else:
                    eta_str = "--:--:--"
                metrics = event.get('metrics', {})
                d_val = metrics.get('loss/d_total', metrics.get('d_loss', event.get('d_loss')))
                g_val = metrics.get('loss/g_total', metrics.get('g_loss', event.get('g_loss')))
                loss_items = []
                if d_val is not None and isinstance(d_val, (int, float)) and math.isfinite(d_val):
                    loss_items.append(f"D={d_val:.4f}")
                if g_val is not None and isinstance(g_val, (int, float)) and math.isfinite(g_val):
                    loss_items.append(f"G={g_val:.4f}")
                loss_str = (" · " + " ".join(loss_items)) if loss_items else ""
                progress_line = f"step {step:,} / {total:,} ({pct:.1f}%){loss_str} · {rate_str} · ETA {eta_str}"
                # stderr is a bounded _Stream (never a TTY): one line per progress event.
                self.output.stderr.write(f"{progress_line}\n")
            else:
                metrics = event.get('metrics', {})
                values = ' '.join(f'{label}={metrics[key]:.6g}' for key, label in
                                  (('loss/d_total', 'D'), ('loss/g_total', 'G')) if key in metrics)
                details = ' | '.join(_progress_details(event))
                self.output.stderr.write(f"step {event['step']}" + (f': {values}' if values else '')
                                         + (f' | {details}' if details else '') + '\n')
            if reminder:
                self.output.stderr.write(f'reminder: {reminder}\n')

        elif event.get('event') in ('metric', 'preview'):
            # Suppress routine intermediate metric and preview lines
            return
        elif event.get('event') == 'checkpoint':
            step = event.get('step', '?')
            path = event.get('checkpoint_path', '')
            step_str = f"{step:,}" if isinstance(step, int) else str(step)
            self.output.stderr.write(f"[CHECKPOINT] step {step_str}: saved to {path}\n")
        elif event.get('event') in ('evaluation', 'evaluation_result'):
            step = event.get('step', '?')
            step_str = f"{step:,}" if isinstance(step, int) else str(step)
            metric_id = event.get('metric_id') or next(iter(event.get('metrics', {}).keys()), 'eval')
            val = event.get('value')
            if val is None and 'metrics' in event:
                val = event['metrics'].get(metric_id)
            val_str = f"{val:.2f}" if isinstance(val, (int, float)) else str(val)
            is_best = event.get('best', False)
            best_tag = " (new best!)" if is_best else ""
            self.output.stderr.write(f"[EVAL] step {step_str}: {metric_id} = {val_str}{best_tag}\n")
        elif event.get('event') == 'start':
            init_transfer = event.get('init_transfer')
            if isinstance(init_transfer, dict):
                from .weight_transfer import format_init_transfer_summary
                self.output.stderr.write(format_init_transfer_summary(init_transfer) + '\n')
            self.output.stderr.write(f"start at step {event.get('step', '?')}\n")
        else:
            message = event.get('error') or event.get('reason') or event.get('stop_reason')
            self.output.stderr.write(f"{event.get('event', 'status')} at step {event.get('step', '?')}" +
                                     (f": {message}" if message else '') + '\n')

    def deliver(self, event):
        self(event)
        return True

    @property
    def disabled(self):
        return False

    def close(self):
        # The CLI owns the lifetime, including the final result after execution.
        pass


class TrainingOutput:
    def __init__(self, stdout, stderr, progress_json, progress_every=None, quiet=False):
        from .console_settings import ConsolePolicy
        self.policy = ConsolePolicy(progress_every=progress_every)
        self.stdout, self.stderr = stdout, stderr
        self.progress_json = progress_json
        self.quiet = quiet
        self.evaluation_reminder = None
        self.dashboard_url = None
        self.viewer_enabled = None
        self.progress = CLIProgress(self)

    def configure(self, run_dir, *, progress_every=None, evaluation_reminder=None, dashboard_url=None, viewer_enabled=None):
        from .console_settings import ConsolePolicy
        self.policy.close()
        self.policy = ConsolePolicy(run_dir, progress_every=progress_every)
        self.evaluation_reminder = evaluation_reminder
        if dashboard_url is not None:
            self.dashboard_url = dashboard_url
        if viewer_enabled is not None:
            self.viewer_enabled = viewer_enabled

    def result(self, result, *, run_dir=None, human=False, dashboard_url=None):
        if getattr(self, "quiet", False) and not self.progress_json:
            return
        if not self.progress_json and human:
            manifest = result if isinstance(result, dict) else {}
            status = manifest.get('status', 'complete')
            step = manifest.get('steps', 0)
            total_steps = manifest.get('config', {}).get('training', {}).get('steps') or manifest.get('total_steps', step)
            pct = (step / total_steps * 100) if total_steps else 100.0
            elapsed_sec = manifest.get('training_seconds') or manifest.get('seconds', 0)
            dur_str = human_duration(elapsed_sec) or "0s"
            rate = manifest.get('steps_per_second')
            rate_str = f"{rate:.1f} it/s" if rate is not None else "-- it/s"
            run_id = manifest.get('run_id') or (Path(run_dir).name if run_dir else "")

            best_str = best_label = None
            has_best = bool(manifest.get('best_checkpoint') or manifest.get('best'))
            if run_dir:
                try:
                    from .summary import read_summary_json
                    s_data = read_summary_json(run_dir)
                    if s_data and s_data.get('best'):
                        has_best = True
                        b = s_data['best']
                        best_str = f"{b.get('value', 0):.2f} ({b.get('metric')} at step {b.get('step', 0):,})"
                        # summary.best_fid is set only when the primary metric is an FID.
                        best_label = "Best FID:" if s_data.get('best_fid') is not None else "Best:    "
                except Exception:
                    pass

            ckpt_path = manifest.get('checkpoint_path') or (f"checkpoints/{step:07d}/state.pt" if step else "--")

            lines = ["=" * 60]
            if status == "complete":
                lines.append("Training complete")
                lines.append(f"  Steps:       {step:,} / {total_steps:,} ({pct:.1f}%)")
                lines.append(f"  Time:        {dur_str} ({rate_str})")
                if best_str:
                    lines.append(f"  {best_label}    {best_str}")
                lines.append(f"  Checkpoint:  {ckpt_path}")
                if run_dir:
                    export_ckpt = "best" if has_best else "latest"
                    lines.append(f"  Export:      hypergan export {run_dir} --checkpoint {export_ckpt}")
                    dash_url = dashboard_url if dashboard_url is not None else self.dashboard_url
                    if dash_url is None and self.viewer_enabled is not False:
                        no_server = "--no-server" in sys.argv or (
                            isinstance(manifest.get("config"), dict)
                            and isinstance(manifest["config"].get("run"), dict)
                            and manifest["config"]["run"].get("viewer") is False
                        )
                        if not no_server:
                            run_path = Path(run_dir)
                            if (run_path / "manifest.json").is_file():
                                try:
                                    from .web_autostart import viewer_status
                                    v_stat = viewer_status(run_path)
                                    if v_stat.get("status") in ("ready", "starting"):
                                        port = v_stat.get("port") or 8765
                                        dash_url = v_stat.get("url") or f"http://localhost:{port}/runs/{run_id}"
                                except Exception:
                                    pass
                            else:
                                dash_url = f"http://localhost:8765/runs/{run_id}"
                    if dash_url:
                        lines.append(f"  Dashboard:   {dash_url}")
            else:
                lines.append(f"Training {status} at step {step:,}")
                lines.append(f"  Time elapsed: {dur_str} ({rate_str})")
                lines.append(f"  Latest checkpoint: {ckpt_path}")
                if run_dir:
                    lines.append(f"  Resume run:   hypergan resume {run_dir}")
            lines.append("=" * 60)
            self.stdout.write("\n".join(lines) + "\n")
            return

        value = {'event': 'result', 'manifest': result} if self.progress_json else result
        encoded = json.dumps(value, allow_nan=False, sort_keys=not self.progress_json) + '\n'
        if len(encoded.encode('utf-8')) > MAX_LINE_BYTES:
            self.stderr.write('warning: CLI result exceeds 65536 bytes; read the durable run manifest.json\n')
            encoded = json.dumps({'event': 'output_omitted', 'reason': 'result_exceeds_output_limit',
                                  'read': str(os.path.join(run_dir, 'manifest.json')) if run_dir is not None else 'manifest.json in the run directory'}) + '\n'
        self.stdout.write(encoded)


@contextmanager
def training_output(*, progress_json=False, progress_every=None, quiet=False):
    """Bound all train/resume output; close and reap drains within finite grace.

    Per stream: 16 queued lines in the parent, 16 in the child, one partial and
    one in-flight line per stage; each line is at most 64 KiB. Full queues drop
    oldest lines, oversized lines are omitted, and closed consumers do not fail
    training. Shutdown gets one shared second plus forced process cleanup.
    """
    originals = sys.stdout, sys.stderr
    stdout = stderr = native = output = None
    try:
        native = _NativeStreams()
        stdout = _Stream(originals[0], 1)
        stderr = _Stream(originals[1], 2)
        sys.stdout, sys.stderr = stdout, stderr
        output = TrainingOutput(stdout, stderr, progress_json, progress_every, quiet=quiet)
        yield output
    finally:
        if output is not None:
            output.policy.close()
        # Flush cached Python and C stdio while both independent input drains
        # are alive. Otherwise interpreter/libc finalization could write those
        # buffers into the restored, already full destination and hang exit.
        try:
            if stdout is not None and stderr is not None:
                _flush_cached_streams(originals)
                native.flush()
        finally:
            sys.stdout, sys.stderr = originals
            deadline = time.monotonic() + CLOSE_SECONDS
            try:
                if stdout is not None:
                    stdout.close(deadline)
            finally:
                if stderr is not None:
                    stderr.close(deadline)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--drain':
        raise SystemExit('Internal output drain requires a parent PID')
    _drain(int(sys.argv[2]))
