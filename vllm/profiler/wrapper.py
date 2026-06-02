# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Literal, Optional

import torch
from torch._C._profiler import _ExperimentalConfig
from typing_extensions import override

from vllm.config import ProfilerConfig
from vllm.logger import init_logger

logger = init_logger(__name__)


def _make_execution_trace_observer(
    trace_dir: str,
    worker_name: str,
) -> Optional["torch.profiler.ExecutionTraceObserver"]:
    """Create and register an ExecutionTraceObserver (Chakra ET).

    Returns ``None`` when the current PyTorch build does not ship the
    observer (requires PyTorch >= 2.1).
    """
    try:
        from torch.profiler import ExecutionTraceObserver  # type: ignore[attr-defined]
    except ImportError:
        logger.warning(
            "ExecutionTraceObserver is not available in this PyTorch build "
            "(requires >= 2.1). Chakra ET tracing will be disabled."
        )
        return None

    import os
    os.makedirs(trace_dir, exist_ok=True)
    output_path = os.path.join(trace_dir, f"{worker_name}.et.json")
    et = ExecutionTraceObserver()
    et.register_callback(output_path)
    logger.info(
        "ExecutionTraceObserver registered – ET trace will be written to: %s",
        output_path,
    )
    return et


class WorkerProfiler(ABC):
    def __init__(self, profiler_config: ProfilerConfig) -> None:
        self._delay_iters = profiler_config.delay_iterations
        if self._delay_iters > 0:
            logger.info_once(
                "GPU profiling will start "
                f"{self._delay_iters} steps after start_profile."
            )

        self._max_iters = profiler_config.max_iterations
        if self._max_iters > 0:
            logger.info_once(
                "GPU profiling will stop "
                f"after {self._max_iters} worker steps, "
                "or when stop_profile is received."
            )

        # Track when the profiler gets triggered by start_profile
        self._active_iteration_count = 0
        self._active = False

        # Track when the profiler is actually running
        self._profiling_for_iters = 0
        self._running = False

    @abstractmethod
    def _start(self) -> None:
        """Start the profiler."""
        pass

    @abstractmethod
    def _stop(self) -> None:
        """Stop the profiler."""
        pass

    def _call_start(self) -> None:
        """Call _start with error handling but no safeguards."""
        try:
            self._start()
            self._running = True  # Only mark as running if start succeeds
        except Exception as e:
            logger.warning("Failed to start profiler: %s", e)

    def _call_stop(self) -> None:
        """Call _stop with error handling but no safeguards."""
        try:
            self._stop()
            logger.info_once("Profiler stopped successfully.", scope="local")
        except Exception as e:
            logger.warning("Failed to stop profiler: %s", e)
        self._running = False  # Always mark as not running, assume stop worked

    def start(self) -> None:
        """Attempt to start the profiler, accounting for delayed starts."""
        if self._active:
            logger.debug(
                "start_profile received when profiler is already active. "
                "Ignoring request."
            )
            return
        self._active = True
        if self._delay_iters == 0:
            self._call_start()

    def step(self) -> None:
        """Update the profiler state at each worker step,
        to handle delayed starts and max iteration limits."""
        if not self._active:
            return

        self._active_iteration_count += 1

        if (
            not self._running
            and self._delay_iters > 0
            and self._active_iteration_count == self._delay_iters
        ):
            logger.info_once("Starting profiler after delay...", scope="local")
            self._call_start()

        if self._running:
            self._profiling_for_iters += 1

        if (
            self._max_iters > 0
            and self._running
            and self._profiling_for_iters > self._max_iters
        ):
            # Automatically stop the profiler after max iters
            # will be marked as not running, but leave as active so that stop
            # can clean up properly
            logger.info_once(
                "Max profiling iterations reached. Stopping profiler...", scope="local"
            )
            self._call_stop()
            return

    def stop(self) -> None:
        """Attempt to stop the profiler, accounting for overlapped calls."""
        if not self._active:
            logger.debug(
                "stop_profile received when profiler is not active. Ignoring request."
            )
            return
        self._active = False
        self._active_iteration_count = 0
        self._profiling_for_iters = 0

        if self._running:
            self._call_stop()

    def shutdown(self) -> None:
        """Ensure profiler is stopped when shutting down."""
        logger.info_once("Shutting down profiler", scope="local")
        if self._running:
            self.stop()

    def annotate_context_manager(self, name: str):
        """Return a context manager to annotate profiler traces."""
        return nullcontext()


TorchProfilerActivity = Literal["CPU", "CUDA", "XPU"]
TorchProfilerActivityMap = {
    "CPU": torch.profiler.ProfilerActivity.CPU,
    "CUDA": torch.profiler.ProfilerActivity.CUDA,
    "XPU": torch.profiler.ProfilerActivity.XPU,
}


class TorchProfilerWrapper(WorkerProfiler):
    def __init__(
        self,
        profiler_config: ProfilerConfig,
        worker_name: str,
        local_rank: int,
        activities: list[TorchProfilerActivity],
    ) -> None:
        super().__init__(profiler_config)

        self.local_rank = local_rank
        self.profiler_config = profiler_config
        self._worker_name = worker_name
        torch_profiler_trace_dir = profiler_config.torch_profiler_dir
        if local_rank in (None, 0):
            logger.info_once(
                "Torch profiling enabled. Traces will be saved to: %s",
                torch_profiler_trace_dir,
                scope="local",
            )
            logger.debug(
                "Profiler config: record_shapes=%s,"
                "profile_memory=%s,with_stack=%s,with_flops=%s",
                profiler_config.torch_profiler_record_shapes,
                profiler_config.torch_profiler_with_memory,
                profiler_config.torch_profiler_with_stack,
                profiler_config.torch_profiler_with_flops,
            )

        self.dump_cpu_time_total = "CPU" in activities and len(activities) == 1

        # --- Execution Trace Observer (Chakra ET) -------------------------
        self._et_observer: Optional[
            "torch.profiler.ExecutionTraceObserver"
        ] = None
        if profiler_config.execution_trace_observer:
            self._et_observer = _make_execution_trace_observer(
                trace_dir=torch_profiler_trace_dir,
                worker_name=worker_name,
            )

        # --- Schedule -------------------------------------------------------
        # When max_iterations > 0, use a torch.profiler.schedule so that
        # on_trace_ready (tensorboard_trace_handler) fires automatically after
        # the configured number of profiler.step() calls.  This is the ONLY
        # reliable way to produce chrome traces when the worker is a subprocess
        # (MultiprocExecutor, i.e. TP > 1): without a schedule, stop() does
        # NOT invoke on_trace_ready and the fallback export_chrome_trace() can
        # OOM-kill the subprocess for large traces.
        #
        # When max_iterations == 0 (unbounded), no schedule is set.  Chrome
        # traces will NOT be written — only the ET observer (Chakra ET) file
        # is produced, since it is flushed by profiler.stop() at the C++ level.
        self._use_schedule = profiler_config.max_iterations > 0
        schedule_kwargs: dict = {}
        if self._use_schedule:
            schedule_kwargs["schedule"] = torch.profiler.schedule(
                wait=0,
                warmup=0,
                active=profiler_config.max_iterations,
                repeat=1,
            )

        profile_kwargs: dict = dict(
            activities=[
                TorchProfilerActivityMap[activity] for activity in activities
            ],
            record_shapes=profiler_config.torch_profiler_record_shapes,
            profile_memory=profiler_config.torch_profiler_with_memory,
            with_stack=profiler_config.torch_profiler_with_stack,
            with_flops=profiler_config.torch_profiler_with_flops,
            experimental_config=_ExperimentalConfig(
                enable_cuda_sync_events=(
                    profiler_config.enable_cuda_sync_events
                ),
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                torch_profiler_trace_dir,
                worker_name=worker_name,
                use_gzip=profiler_config.torch_profiler_use_gzip,
            ),
            **schedule_kwargs,
        )
        if self._et_observer is not None:
            profile_kwargs["execution_trace_observer"] = self._et_observer

        self.profiler = torch.profiler.profile(**profile_kwargs)

    @override
    def step(self) -> None:
        """Advance the torch profiler schedule at each worker step.

        When a schedule is active (max_iterations > 0), this drives the
        profiler's WAIT → WARMUP → ACTIVE → RECORD_AND_SAVE state machine
        so that on_trace_ready fires automatically after the configured
        number of active steps.  Without calling profiler.step(), the
        schedule never advances and on_trace_ready is never triggered.

        When no schedule is used (max_iterations == 0), profiler.step() is
        still called to emit ``ProfilerStep#N`` annotations in the chrome
        trace.  These markers are required by chakra_trace_link to define
        the analysis window; without them the tool falls back to the entire
        trace window and is far more likely to OOM during preprocessing.
        """
        super().step()
        if self._running:
            self.profiler.step()

    @override
    def _start(self) -> None:
        self.profiler.start()

    @override
    def _stop(self) -> None:
        self.profiler.stop()

        # When a schedule was used, on_trace_ready already fired during
        # profiler.step() after max_iterations steps — the chrome trace
        # (*.pt.trace.json.gz) is already on disk.
        #
        # When NO schedule was used (max_iterations == 0), on_trace_ready
        # is never called by stop().  We intentionally do NOT call
        # export_chrome_trace() here because for unbounded profiling sessions
        # the trace can be multiple GiB, and serializing it in-process will
        # OOM-kill the worker subprocess (SIGKILL cannot be caught).
        # Only the ET observer file will be produced in this mode.
        if not self._use_schedule:
            logger.warning(
                "No chrome trace written because max_iterations is 0 "
                "(unbounded profiling).  Set "
                "--profiler-config.max_iterations=<N> to produce chrome "
                "traces safely.  The Execution Trace (*.et.json) was still "
                "written by profiler.stop()."
            )

        # Unregister the ET observer so the trace file is flushed & closed.
        if self._et_observer is not None:
            try:
                self._et_observer.unregister_callback()
                logger.info("ExecutionTraceObserver unregistered successfully.")
            except Exception as e:
                logger.warning(
                    "Failed to unregister ExecutionTraceObserver: %s", e
                )

        profiler_config = self.profiler_config
        rank = self.local_rank
        if profiler_config.torch_profiler_dump_cuda_time_total:
            profiler_dir = profiler_config.torch_profiler_dir
            profiler_out_file = f"{profiler_dir}/profiler_out_{rank}.txt"
            sort_key = "self_cuda_time_total"
            table = self.profiler.key_averages().table(
                sort_by=sort_key, row_limit=-1)

            with open(profiler_out_file, "w") as f:
                print(table, file=f)

            # only print profiler results on rank 0
            if rank == 0:
                print(table)
        if self.dump_cpu_time_total and rank == 0:
            logger.info(
                self.profiler.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=50
                )
            )

    @override
    def annotate_context_manager(self, name: str):
        return torch.profiler.record_function(name)


class CudaProfilerWrapper(WorkerProfiler):
    def __init__(self, profiler_config: ProfilerConfig) -> None:
        super().__init__(profiler_config)
        # Note: lazy import to avoid dependency issues if CUDA is not available.
        import torch.cuda.profiler as cuda_profiler

        self._cuda_profiler = cuda_profiler

    @override
    def _start(self) -> None:
        self._cuda_profiler.start()

    @override
    def _stop(self) -> None:
        self._cuda_profiler.stop()

    @override
    def annotate_context_manager(self, name: str):
        return torch.cuda.nvtx.range(name)
