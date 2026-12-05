"""Check full versus cached arithmetic in FP32; restore stored BF16 weights exactly."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from qcc_transformer.retention import prefill_capture


@contextmanager
def fp32_parameters(model):
    parameters = [(parameter, parameter.dtype) for parameter in model.parameters()]
    try:
        for parameter, _ in parameters:
            parameter.data = parameter.data.float()
        yield
    finally:
        for parameter, dtype in parameters:
            parameter.data = parameter.data.to(dtype=dtype)
        assert all(parameter.dtype == dtype for parameter, dtype in parameters)


@torch.inference_mode()
def fp32_full_check(model, context, continuation, chunk, score_cached):
    # FP32 efficient attention avoids allocating the full quadratic attention matrix.
    with fp32_parameters(model), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        cache, _, tails = prefill_capture(model, context, 32, chunk)
        del tails
        cached = score_cached(model, cache, context.shape[1], continuation)
        native_input = torch.cat((context, continuation), dim=1)
        native_out = model(input_ids=native_input, attention_mask=torch.ones_like(native_input),
                           use_cache=False, logits_to_keep=continuation.shape[1])
        native = native_out.logits[0, :-1].float()
        targets = continuation[0, 1:]
        a = float(F.cross_entropy(cached, targets).item())
        b = float(F.cross_entropy(native, targets).item())
        return dict(chunked_nll=a, native_nll=b, nll_absolute_difference=abs(a-b),
                    top1_agreement=float((cached.argmax(-1) == native.argmax(-1)).float().mean().item()),
                    mean_absolute_logit_difference=float((cached-native).abs().mean().item()),
                    max_absolute_logit_difference=float((cached-native).abs().max().item()),
                    weight_values="stored BF16 values represented exactly in FP32", attention_backend="efficient")
