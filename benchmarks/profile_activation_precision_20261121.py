"""Bounded QIN activation-precision diagnosis and memory-path profile.

Reuses the completed sixth-logit receipt. Does not change production arithmetic
or pretrained files. A Q8_1-like activation control is an experiment, not an
implementation of the independent engine's complete quantized dot product.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIX = [151644, 30350, 148461, 66459, 172006, 189594]


def idle_server():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:8261/health', timeout=3) as response:
        status = json.load(response)
    if status.get('engine') != 'qin_native' or not status.get('ok') or status.get('busy'):
        raise RuntimeError('Diagnostic requires the existing QIN server to be healthy and idle')


def q8_activation(vector):
    import torch
    blocks = vector.reshape(-1, 32)
    scale = blocks.abs().amax(dim=1, keepdim=True) / 127.0
    ratio = blocks / torch.where(scale == 0, torch.ones_like(scale), scale)
    quant = ratio.sign() * torch.floor(ratio.abs() + 0.5)
    return (quant * scale.to(torch.float16).to(torch.float32)).reshape_as(vector)


def main():
    import torch
    from qin.runtime import QINRuntime
    from qin.weight_memory import _host_available_bytes
    output = ROOT / 'benchmarks/results/qin_activation_precision_profile_20261121.json'
    if output.exists():
        raise FileExistsError(output)
    prior_path = ROOT / 'benchmarks/results/qin_arabic_native_sixth_logits_20261121.json'
    prior = json.loads(prior_path.read_text('utf-8'))
    reference = json.loads((ROOT / 'benchmarks/results/nonspec_reference_20261121.json').read_text('utf-8'))
    idle_server()
    free, total = torch.cuda.mem_get_info()
    if free < 5 * (1 << 30) or (_host_available_bytes() or 0) < 30 * (1 << 30):
        raise RuntimeError('Insufficient shared-memory headroom for bounded diagnostic')
    receipt = {'schema': 'qin.activation_precision_profile.v1',
               'created_utc': datetime.now(timezone.utc).isoformat(),
               'gpu_budget_gib': 3, 'host_budget_gib': 24, 'workspace_mib': 256,
               'gpu_free_before_bytes': free, 'prefix': PREFIX,
               'prior_sixth_receipt_sha256': hashlib.sha256(prior_path.read_bytes()).hexdigest(),
               'prior_fp32_sixth_margin': prior['sixth_candidate_margin'],
               'weights_modified': False, 'production_arithmetic_modified': False,
               'q8_control_is_exact_llama_mmvq': False,
               'source_sha256': {}, 'q8_steps': []}
    for rel in ('qin/weight_memory.py', 'qin/runtime.py', 'qin/gguf_cuda.py',
                'qin/qwen35_delta.py', 'qin/qwen35_attention.py', 'qin/qwen35_text_decoder.py'):
        receipt['source_sha256'][rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    runtime = None
    failure = None
    try:
        runtime = QINRuntime(device='cuda', host_budget_gib=24, gpu_budget_gib=3, workspace_mib=256)
        decoder = runtime.decoder
        memory = decoder.weight_memory
        source_before = tuple(memory._identity)
        timings = defaultdict(lambda: {'calls': 0, 'seconds': 0.0})
        originals = {}
        active = [False]
        for method in ('projection', '_window', 'tensor', '_check_workspace', 'assert_source'):
            originals[method] = getattr(memory, method)
            def timed(*args, _name=method, **kwargs):
                start = time.perf_counter()
                try:
                    return originals[_name](*args, **kwargs)
                finally:
                    if active[0]:
                        timings[_name]['calls'] += 1
                        timings[_name]['seconds'] += time.perf_counter() - start
            setattr(memory, method, timed)
        with torch.inference_mode():
            start = time.perf_counter()
            _, state, _ = decoder.forward_token(PREFIX[0], include_logits=True)
            receipt['fp32_cold_token_seconds'] = time.perf_counter() - start
            print(json.dumps({'event': 'profile_cache_loaded', 'seconds': receipt['fp32_cold_token_seconds']}), flush=True)
            idle_server()
            before = memory.stats()
            active[0] = True
            layer_times = []
            layer_last = [time.perf_counter()]
            def on_block(layer, hidden, kind):
                now = time.perf_counter()
                layer_times.append({'layer': layer, 'kind': kind, 'seconds': now - layer_last[0]})
                layer_last[0] = now
            start = time.perf_counter()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                _, state, logits = decoder.forward_token(PREFIX[1], state, include_logits=True, on_block=on_block)
            torch.cuda.synchronize()
            receipt['fp32_instrumented_warm_token_seconds'] = time.perf_counter() - start
            active[0] = False
            receipt['profile'] = {'nested_method_wall_times': dict(timings), 'blocks': layer_times,
                'cpu_events': [{'key': item.key, 'count': item.count, 'self_cpu_time_us': item.self_cpu_time_total,
                                'cpu_time_us': item.cpu_time_total} for item in profiler.key_averages()
                               if item.key in ('aten::_local_scalar_dense', 'aten::isfinite', 'aten::all',
                                               'aten::copy_', 'aten::einsum', 'aten::bmm', 'aten::item')],
                'memory_before': before, 'memory_after': memory.stats()}
            print(json.dumps({'event': 'profile_complete', 'methods': dict(timings),
                              'cpu_events': receipt['profile']['cpu_events']}), flush=True)
            for method, original in originals.items():
                setattr(memory, method, original)
            del state, logits
            base_projection = memory.projection
            q8_calls = [0]
            def transformed_projection(name, x, **kwargs):
                if memory.reader.tensor_info(name)['ggml_type'] in (12, 14):
                    x = q8_activation(x)
                    q8_calls[0] += 1
                return base_projection(name, x, **kwargs)
            memory.projection = transformed_projection
            state = None
            refs = reference['references']['arabic']['response']['logprobs']
            for index, token in enumerate(PREFIX):
                idle_server()
                start = time.perf_counter()
                _, state, logits = decoder.forward_token(token, state, include_logits=True)
                probabilities = logits.double().log_softmax(0).cpu()
                values, ids = torch.topk(logits, 20)
                values, ids = values.cpu().tolist(), ids.cpu().tolist()
                top = [{'token_id': tid, 'text': runtime.tokenizer.decode([tid]),
                        'bytes_hex': runtime.tokenizer.token_bytes(tid).hex(), 'logit': val,
                        'logprob': float(probabilities[tid])} for val, tid in zip(values, ids)]
                step = {'position': index + 1, 'seconds': time.perf_counter() - start,
                        'top20': top, 'reference_label': refs[index]['token'],
                        'selected_label_matches_reference': top[0]['text'] == refs[index]['token']}
                receipt['q8_steps'].append(step)
                print(json.dumps({'event': 'q8_step', 'position': index + 1,
                                  'seconds': step['seconds'], 'top3': top[:3],
                                  'matches_reference': step['selected_label_matches_reference']}, ensure_ascii=True), flush=True)
            receipt['q8_sixth_margin'] = float(logits[154876] - logits[182191])
            receipt['q8_projection_calls'] = q8_calls[0]
            receipt['final_weight_memory'] = memory.stats()
            memory.assert_source()
            receipt['source_identity_unchanged'] = source_before == tuple(memory._identity)
            receipt['all_six_labels_match_reference'] = all(s['selected_label_matches_reference'] for s in receipt['q8_steps'])
            memory.projection = base_projection
    except Exception as exc:
        failure = exc
        receipt['failure'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
    finally:
        if runtime is not None:
            runtime.close()
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        with output.open('x', encoding='utf-8') as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=True)
            handle.write('\n')
        print(json.dumps({'event': 'receipt', 'path': str(output), 'failure': receipt.get('failure'),
                          'all_six_labels_match_reference': receipt.get('all_six_labels_match_reference'),
                          'q8_sixth_margin': receipt.get('q8_sixth_margin')}), flush=True)
    if failure:
        raise failure


if __name__ == '__main__':
    main()
