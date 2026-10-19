import logging
import os

import torch

from SpecEmbedding.config import config


def configure_runtime_cache():
    """Use writable cache directories in sandboxed or restricted environments."""
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
    os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)


def _runtime_cuda_uuid_string(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        try:
            return value.decode("ascii", errors="strict")
        except UnicodeDecodeError as error:
            raise RuntimeError("CUDA runtime UUID bytes are not strict ASCII") from error
    cuuid_type = getattr(torch._C, "_CUuuid", None)
    if cuuid_type is not None and type(value) is cuuid_type:
        return str(value)
    raise RuntimeError(
        "CUDA runtime UUID has unsupported type "
        f"{type(value).__module__}.{type(value).__qualname__}: {value!r}"
    )


def _verify_expected_cuda_uuid(
    device: torch.device, visible_device_count: int, expected_uuid: str
) -> dict:
    if device.type != "cuda" or device.index != 0:
        raise RuntimeError(
            "Expected-UUID strict launch requires the explicit logical device cuda:0"
        )
    if type(visible_device_count) is not int or visible_device_count != 1:
        raise RuntimeError(
            "Expected-UUID strict launch requires exactly one CUDA-visible device; "
            f"observed count={visible_device_count}"
        )

    from SpecEmbedding.utils.pairwise_resource_probe import (
        canonical_physical_gpu_uuid,
        validate_cuda_uuid_mapping,
    )

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    observed_value = None
    try:
        expected_canonical = canonical_physical_gpu_uuid(
            expected_uuid, label="Expected physical GPU UUID"
        )
        visible_tokens = [token.strip() for token in (visible_devices or "").split(",")]
        if len(visible_tokens) != 1 or not visible_tokens[0]:
            raise ValueError("CUDA_VISIBLE_DEVICES must contain exactly one nonempty UUID token")
        visible_canonical = canonical_physical_gpu_uuid(
            visible_tokens[0], label="CUDA_VISIBLE_DEVICES physical GPU UUID"
        )
        if visible_canonical != expected_canonical:
            raise ValueError(
                "CUDA_VISIBLE_DEVICES UUID differs from SPECEMBEDDING_EXPECTED_CUDA_UUID"
            )
        properties = torch.cuda.get_device_properties(device.index)
        observed_value = getattr(properties, "uuid", None)
        observed_uuid = _runtime_cuda_uuid_string(observed_value)
        proof = validate_cuda_uuid_mapping(
            device_name=str(device),
            expected_gpu_uuid=expected_uuid,
            observed_gpu_uuid=observed_uuid,
            visible_devices=visible_devices,
            visible_device_count=visible_device_count,
        )
    except (AttributeError, TypeError, ValueError, RuntimeError) as error:
        observed_repr = repr(observed_value)
        observed_type = type(observed_value)
        raise RuntimeError(
            "Strict CUDA UUID verification failed: "
            f"expected={expected_uuid!r}, actual={observed_repr}, "
            f"type={observed_type.__module__}.{observed_type.__qualname__}: {error}"
        ) from error

    logging.info(
        "Verified strict CUDA physical UUID: expected=%s actual=%s canonical=%s",
        expected_uuid,
        observed_uuid,
        proof["observed_gpu_uuid_canonical"],
    )
    return proof


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    requested_device = torch.device(device or config.general.device)
    require_cuda = os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") == "1"
    expected = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE")
    expected_uuid = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_UUID")
    if expected_uuid is not None and not require_cuda:
        raise RuntimeError(
            "SPECEMBEDDING_EXPECTED_CUDA_UUID requires SPECEMBEDDING_REQUIRE_CUDA=1"
        )
    if require_cuda:
        if requested_device.type != "cuda" or requested_device.index is None:
            raise RuntimeError("Strict GPU launch requires an explicit cuda:N device; CPU fallback is disabled")
        if expected is not None and str(requested_device) != expected:
            raise RuntimeError(f"Strict GPU launch expects {expected}, but training requested {requested_device}")
    if requested_device.type != "cuda":
        return requested_device

    if not torch.cuda.is_available():
        if require_cuda:
            raise RuntimeError(f"CUDA unavailable for {requested_device}; strict GPU launch forbids CPU fallback")
        logging.warning("CUDA device %s was requested, but CUDA is unavailable. Falling back to CPU.", requested_device)
        return torch.device("cpu")

    if expected_uuid is not None:
        visible_device_count = torch.cuda.device_count()
        if requested_device.index is not None and requested_device.index >= visible_device_count:
            raise ValueError(
                f"Requested device {requested_device}, but only {visible_device_count} CUDA device(s) are available."
            )
        _verify_expected_cuda_uuid(requested_device, visible_device_count, expected_uuid)
    elif requested_device.index is not None and requested_device.index >= torch.cuda.device_count():
        raise ValueError(
            f"Requested device {requested_device}, but only {torch.cuda.device_count()} CUDA device(s) are available."
        )

    return requested_device


def setup_logging(log_file=None):
    handlers = [
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ] if log_file else [logging.StreamHandler()]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


def startup_logging(args, message: str = "Start"):
    logging.info("=" * 50)
    logging.info(message)
    logging.info("=" * 50)
    logging.info("Parsed Arguments:")
    for key, value in vars(args).items():
        logging.info("  %s: %s", key, value)

    device = resolve_device(getattr(args, "device", None))
    if device.type == "cuda":
        logging.info("Using device: %s (%s)", device, torch.cuda.get_device_name(device))
    else:
        logging.info("Using device: %s", device)
