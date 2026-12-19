"""Five simultaneously active sequences driven by real NVRTC token math.

Tests exercise the scheduler, not a full language model or an HTTP service.
CPU recurrence is an independent arithmetic oracle for the CUDA producer.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.silicon.continuous_batch import BatchRequest, ContinuousBatchScheduler
from atlas.silicon.nvrtc_driver import get_driver

ADVANCE_CU = r'''
extern "C" __global__ void advance(const int* input, int* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = (input[2*i] * 17 + 11 + input[2*i+1]) % 997;
}
'''


def expected_tokens(request):
    context, output = list(request.prompt_tokens), []
    for _ in range(request.max_new_tokens):
        token = ((context[-1] if context else 0) * 17 + 11 + len(context)) % 997
        context.append(token)
        output.append(token)
        if token == request.eos_token_id:
            break
    return output


class CudaProducer:
    def __init__(self, device, scheduler):
        assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
        self.device, self.scheduler = device, scheduler
        self.batches = []
        self.driver = get_driver()
        with torch.cuda.device(device):
            self.function = self.driver.get_function(ADVANCE_CU, "advance", device_idx=device)
            self.stream = torch.cuda.Stream(device=device)

    def __call__(self, states):
        ids = tuple(state.request.id for state in states)
        self.batches.append(ids)
        blocks = [block for state in states for block in self.scheduler.kv.block_table(state.request.id)]
        assert len(blocks) == len(set(blocks)), "active sequences alias KV blocks"
        inputs = [[state.tokens[-1] if state.tokens else 0, len(state.tokens)] for state in states]
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            values = torch.tensor(inputs, dtype=torch.int32, device=f"cuda:{self.device}")
            output = torch.empty(len(states), dtype=torch.int32, device=f"cuda:{self.device}")
            self.driver.launch(self.function, (1, 1, 1), (64, 1, 1), [values, output, len(states)],
                               stream_ptr=self.stream.cuda_stream)
            return output.cpu().tolist()


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("round_number", [0, 1, 2])
def test_five_active_slots_bursts_eos_and_continuous_replacement(device, round_number):
    scheduler = ContinuousBatchScheduler(max_seqs=5, max_batch_tokens=64, kv_blocks=128, block_size=4)
    producer = CudaProducer(device, scheduler)
    requests = []
    for index in range(30):
        prompt = tuple((round_number * 31 + index * 13 + position) % 997
                       for position in range(1 + index % 11))
        count = 2 + index * 7 % 17
        if index % 10 == 9:
            count = 0
        request = BatchRequest(f"r{index}", prompt, max_new_tokens=count)
        if index % 7 == 0:
            request.eos_token_id = expected_tokens(request)[1]
        requests.append(request)
    result = scheduler.run(requests, producer)
    assert set(result) == {request.id for request in requests}
    for request in requests:
        expected = expected_tokens(request)
        assert result[request.id].output_tokens == expected
        reason = "stop" if expected and expected[-1] == request.eos_token_id else "length"
        assert result[request.id].finish_reason == reason
    assert scheduler.stats["peak_concurrent"] == 5
    assert max(map(len, producer.batches)) == 5
    assert all(len(batch) <= 5 for batch in producer.batches)
    assert any(any(int(name[1:]) < 5 for name in batch) and
               any(int(name[1:]) >= 5 for name in batch) for batch in producer.batches)
    assert scheduler.stats["generated_tokens"] == sum(len(expected_tokens(request)) for request in requests)
    assert scheduler.stats["admitted"] == scheduler.stats["finished"] == len(requests)
    assert scheduler.kv.stats()["free_blocks"] == 128
    assert scheduler.kv.stats()["live_sequences"] == 0
    print(f"SILICON-110 cuda:{device} round:{round_number}: {scheduler.stats}")


@pytest.mark.parametrize("device", [0, 1])
def test_real_cuda_under_kv_pressure_and_reclaimed_pages(device):
    scheduler = ContinuousBatchScheduler(max_seqs=5, max_batch_tokens=64, kv_blocks=8, block_size=4)
    producer = CudaProducer(device, scheduler)
    requests = [BatchRequest(f"r{i}", tuple(range(i, i + 8)), max_new_tokens=8) for i in range(12)]
    result = scheduler.run(requests, producer)
    assert scheduler.stats["peak_concurrent"] == 2
    for request in requests:
        assert result[request.id].output_tokens == expected_tokens(request)
    assert scheduler.kv.stats()["free_blocks"] == 8
    assert scheduler.kv.stats()["live_sequences"] == 0


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-110 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
