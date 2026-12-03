"""Compile reusable regions and optionally replay the complete Euler sampler."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import threading
from collections import OrderedDict
from typing import Any

import torch


def _map_tensors(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(value, **{
            field.name: _map_tensors(getattr(value, field.name), fn)
            for field in dataclasses.fields(value)
        })
    if isinstance(value, dict):
        return {key: _map_tensors(item, fn) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_map_tensors(item, fn) for item in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported sampler graph input: {type(value).__name__}.")


def _signature(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), value.stride(), value.dtype, value.device)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value), tuple(
            (field.name, _signature(getattr(value, field.name)))
            for field in dataclasses.fields(value)
        ))
    if isinstance(value, dict):
        return (dict, tuple((key, _signature(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_signature(item) for item in value))
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value), value)
    raise TypeError(f"Unsupported sampler graph input: {type(value).__name__}.")


def _tensor_leaves(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        children = (getattr(value, field.name) for field in dataclasses.fields(value))
    elif isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (tuple, list)):
        children = value
    else:
        return []
    return [tensor for child in children for tensor in _tensor_leaves(child)]


def _autocast_signature(device_type):
    enabled = torch.is_autocast_enabled(device_type)
    return (enabled, torch.get_autocast_dtype(device_type) if enabled else None)


@dataclasses.dataclass
class _CapturedSampler:
    graph: Any
    inputs: Any
    output: torch.Tensor
    ready: Any
    # Keep constant step cache storage alive for the lifetime of the graph.
    modulations: Any = None


class TorchSamplerEngine:
    """Lazily compile and capture sampling. Clear before moving or replacing core weights."""

    ALLOWED_COMPILE_MODES: tuple[str, ...] = ("default", "max-autotune-no-cudagraphs")
    MODEL_NAME: str = "Sampler"

    def __init__(self, core, *, compile=False, cuda_graph=False,
                 compile_mode="max-autotune-no-cudagraphs", preserve_precision=True,
                 max_graphs=2):
        if max_graphs < 1:
            raise ValueError(f"{self.MODEL_NAME} cuda_graph_max_entries must be positive.")
        if compile_mode not in self.ALLOWED_COMPILE_MODES:
            raise ValueError(f"{self.MODEL_NAME} compile_mode must disable nested CUDA Graphs.")
        self.core = core
        self.compile_enabled = compile
        self.cuda_graph_enabled = cuda_graph
        self.compile_mode = compile_mode
        self.preserve_precision = preserve_precision
        self.max_graphs = max_graphs
        self._compiled = None
        self._guided_prefix_fn = None
        self._guided_suffix_fn = None
        self._graphs = OrderedDict()
        self._lock = threading.RLock()
        self.capture_count = 0

    @property
    def metadata(self):
        return {
            "torch_compile": self.compile_enabled,
            "torch_compile_mode": self.compile_mode if self.compile_enabled else None,
            "compile_preserve_precision": self.preserve_precision,
            "cuda_graph": self.cuda_graph_enabled,
            "cuda_graph_entries": len(self._graphs),
            "cuda_graph_captures": self.capture_count,
        }

    def clear(self):
        with self._lock:
            for entry in self._graphs.values():
                entry.ready.synchronize()
            self._graphs.clear()
            self._compiled = None
            self._guided_prefix_fn = None
            self._guided_suffix_fn = None

    def _compile_regions(self, options: dict[str, Any]) -> tuple[Any, Any]:
        return tuple(torch.compile(fn, options=options, fullgraph=True, dynamic=False)
                     for fn in (self.core.build_prefix_cache, self.core.run_suffix))

    def _compile_guided_prefix(self, options):
        build_prefix = self.core.build_prefix_cache
        if not hasattr(self.core, "llm") or "_llm_fn" not in inspect.signature(build_prefix).parameters:
            return build_prefix
        # Keep vision embedding eager for PiGDM numerical parity.
        llm = torch.compile(self.core.llm, options=options, fullgraph=True, dynamic=False)
        return functools.partial(build_prefix, _llm_fn=llm)

    def _prepare_step_cache(self, static_inputs, num_steps: int, *, has_rtc_mask: bool,
                            rtc_clean_time: float) -> Any:
        return None

    def _wrap_suffix_with_cache(self, suffix_fn, step_cache, rtc_mask):
        return suffix_fn

    def _sample(self, inputs, num_steps, step_cache=None, *, rtc_clean_time=0.0):
        observation, noise, model_kwargs = inputs
        callbacks = {}
        if self.compile_enabled:
            options = {
                "triton.cudagraphs": False,
                "emulate_precision_casts": self.preserve_precision,
            }
            if self.compile_mode == "max-autotune-no-cudagraphs":
                options.update(max_autotune=True, coordinate_descent_tuning=True)
            if self._compiled is None:
                self._compiled = self._compile_regions(options)
            callbacks = dict(zip(("_prefix_fn", "_suffix_fn"), self._compiled, strict=True))
            if "rtc_guided_target" in model_kwargs:
                if self.compile_mode not in {"legacy", "openpi"}:
                    if self._guided_prefix_fn is None:
                        self._guided_prefix_fn = self._compile_guided_prefix(options)
                    callbacks["_prefix_fn"] = self._guided_prefix_fn
                if self._guided_suffix_fn is None:
                    # The native suffix has autograd formulas for the input VJP.
                    self._guided_suffix_fn = torch.compile(
                        self.core.run_suffix, options=options, fullgraph=True, dynamic=False,
                    )
                callbacks["_suffix_fn"] = self._guided_suffix_fn
        rtc_mask = model_kwargs.get("rtc_prefix_mask")
        if step_cache is not None:
            callbacks["_suffix_fn"] = self._wrap_suffix_with_cache(
                callbacks.get("_suffix_fn", self.core.run_suffix), step_cache, rtc_mask
            )
        if getattr(self.core, "memory_encoder", None) is not None:
            callbacks["_cache_memory"] = True
        if rtc_mask is not None:
            callbacks["rtc_clean_time"] = rtc_clean_time
        return self.core.sample_actions(observation, noise=noise, num_steps=num_steps,
                                        **(model_kwargs | callbacks))

    def sample_actions(self, observation, *, num_steps=10, noise=None, rng=None,
                       inference_delay=0, rtc_clean_time=0.0, **model_kwargs):
        guided = "rtc_guided_target" in model_kwargs
        with torch.inference_mode(not guided), torch.no_grad():
            return self._sample_actions(
                observation, num_steps=num_steps, noise=noise, rng=rng,
                inference_delay=inference_delay, rtc_clean_time=rtc_clean_time,
                guided=guided, model_kwargs=model_kwargs,
            )

    def _sample_actions(self, observation, *, num_steps, noise, rng, inference_delay,
                        rtc_clean_time, guided, model_kwargs):
        if num_steps <= 0:
            raise ValueError("SamplingOptions.num_steps must be positive.")
        horizon = int(getattr(self.core, "action_horizon", 0)) or int(
            noise.shape[1] if noise is not None else 50
        )
        prefix = model_kwargs.get("prefix_actions")
        eff_delay = 0 if prefix is None else min(max(int(inference_delay), 0),
                                                  prefix.shape[1], horizon)
        if not guided and not self.compile_enabled and not self.cuda_graph_enabled:
            extra = (dict(inference_delay=eff_delay, rtc_clean_time=rtc_clean_time)
                     if eff_delay else {})
            return self.core.sample_actions(
                observation, num_steps=num_steps, noise=noise, rng=rng, **extra, **model_kwargs,
            )
        if self.core.training:
            raise RuntimeError(f"{self.MODEL_NAME} inference acceleration requires model.eval().")
        if guided and any(p.requires_grad for p in self.core.parameters()):
            raise RuntimeError("Guided sampler requires frozen inference parameters.")
        device = observation.state.device
        if self.cuda_graph_enabled and device.type != "cuda":
            raise ValueError(f"{self.MODEL_NAME} runtime.cuda_graph requires a CUDA device.")
        with self._lock:
            # Generate once outside capture. Warmup must not consume extra RNG, and
            # replays must receive fresh noise rather than a captured random sample.
            if noise is None:
                noise = torch.randn(
                    observation.state.shape[0], self.core.action_horizon, self.core.action_dim,
                    device=device, dtype=getattr(self.core, "sampling_noise_dtype", torch.float32),
                    generator=rng,
                )
            if eff_delay > 0:
                step_idx = torch.arange(noise.shape[1], device=device)[None, :]
                rtc_mask = (step_idx < eff_delay).expand(
                    observation.state.shape[0], -1).contiguous()
                model_kwargs = {**model_kwargs, "rtc_prefix_mask": rtc_mask}
            else:
                model_kwargs.pop("prefix_actions", None)
                model_kwargs.pop("rtc_prefix_mask", None)
            inputs = (observation, noise, model_kwargs)
            if not self.cuda_graph_enabled:
                cache = (self._prepare_step_cache(inputs, num_steps, has_rtc_mask=False,
                                                  rtc_clean_time=rtc_clean_time)
                         if guided else None)
                return self._sample(inputs, num_steps, step_cache=cache, rtc_clean_time=rtc_clean_time)
            if any(tensor.device != device for tensor in _tensor_leaves(inputs)):
                raise ValueError(f"All graph inputs must share the {self.MODEL_NAME} CUDA device.")
            key = self._graph_key(inputs, num_steps, rtc_clean_time)
            with torch.cuda.device(device):
                entry = self._graphs.get(key)
                if entry is None:
                    if len(self._graphs) >= self.max_graphs:
                        _, evicted = self._graphs.popitem(last=False)
                        evicted.ready.synchronize()
                        del evicted
                    # AMP's weight cache can retain casts made during warmup
                    # outside the graph pool. Record those casts in the graph
                    # instead, so replay never references a freed cache tensor.
                    with torch.autocast(
                        device.type, enabled=torch.is_autocast_enabled(device.type),
                        dtype=torch.get_autocast_dtype(device.type), cache_enabled=False,
                    ):
                        entry = self._capture(inputs, num_steps, device,
                                              rtc_clean_time=rtc_clean_time)
                    self._graphs[key] = entry
                self._graphs.move_to_end(key)
                stream = torch.cuda.current_stream(device)
                stream.wait_event(entry.ready)
                for destination, source in zip(
                    _tensor_leaves(entry.inputs), _tensor_leaves(inputs), strict=True
                ):
                    destination.copy_(source)
                entry.graph.replay()
                # A caller may retain its result across subsequent replays.
                output = entry.output.clone()
                entry.ready.record(stream)
                return output

    @staticmethod
    def _graph_key(inputs, num_steps, rtc_clean_time):
        observation, _, kwargs = inputs
        schedule = (num_steps,)
        if "rtc_prefix_mask" in kwargs:
            schedule += (float(rtc_clean_time),)
        return (*schedule, _signature(inputs), _autocast_signature(observation.state.device.type))

    def _capture(self, inputs, num_steps, device, *, rtc_clean_time=0.0):
        static = _map_tensors(inputs, lambda tensor: tensor.detach().clone())
        has_rtc_mask = "rtc_prefix_mask" in static[2]
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # Compile/autotune and initialize library workspaces before capture.
        with torch.cuda.stream(stream):
            step_cache = self._prepare_step_cache(static, num_steps, has_rtc_mask=has_rtc_mask,
                                                  rtc_clean_time=rtc_clean_time)
            for _ in range(3):
                self._sample(static, num_steps, step_cache, rtc_clean_time=rtc_clean_time)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            output = self._sample(static, num_steps, step_cache, rtc_clean_time=rtc_clean_time)
        ready = torch.cuda.Event()
        ready.record(stream)
        self.capture_count += 1
        return _CapturedSampler(graph, static, output, ready, step_cache)
