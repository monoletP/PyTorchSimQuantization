import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from _pytorchsim_utils import test_result

def test_matmul(device, input_size=128, hidden_size=128, output_size=128):
    torch._dynamo.reset()  # Compile every shape without hitting the recompile limit.
    def custom_matmul(a, b):
        return torch.matmul(a, b)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.float16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.float16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(x1, w1)
    y = custom_matmul(x2, w2)
    test_result("Matmul Forward", res, y, rtol=1e-3, atol=1e-3)

def test_addmm(device, input_size=128, hidden_size=128, output_size=128, bias_rank=1):
    def custom_matmul(bias, a, b):
        return torch.addmm(bias, a, b)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.float16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.float16)
    bias = torch.randn(output_size, dtype=torch.float16) if bias_rank == 1 else torch.randn(input_size, output_size, dtype=torch.float16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(b1, x1, w1)
    y = custom_matmul(b2, x2, w2)
    test_result("Addmm Forward", res, y, rtol=1e-3, atol=1e-3)

def test_addmm2(device, input_size=128, hidden_size=128, output_size=128):
    def custom_matmul(bias, a, b):
        return torch.matmul(a, b) #+ bias
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.float16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.float16)
    bias = torch.randn(input_size, 1, dtype=torch.float16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(b1, x1, w1)
    y = custom_matmul(b2, x2, w2)
    test_result("Addmm2 Forward", res, y, rtol=1e-3, atol=1e-3)

def test_linear(device, input_size=128, hidden_size=128, output_size=128):
    def custom_linear(a, b, bias):
        linear = torch.nn.Linear(hidden_size, output_size)
        linear.weight = torch.nn.Parameter(b)
        linear.bias = torch.nn.Parameter(bias)
        return linear(a)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.float16)
    weight = torch.randn(output_size, hidden_size, dtype=torch.float16)
    bias = torch.randn(output_size, dtype=torch.float16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_linear)
    res = opt_fn(x1, w1, b1)
    y = custom_linear(x2, w2, b2)
    test_result("Linear Forward", res, y, rtol=1e-3, atol=1e-3)

if __name__ == "__main__":
    device = torch.device("npu:0")
    cases = [
        (test_matmul, (32, 32, 32), {}),
        (test_matmul, (128, 128, 128), {}),
        (test_matmul, (256, 256, 256), {}),
        (test_matmul, (128, 256, 256), {}),
        (test_matmul, (128, 63, 56), {}),
        (test_matmul, (128, 61, 56), {}),
        (test_matmul, (129, 56, 56), {}),
        (test_matmul, (129, 61, 56), {}),
        (test_matmul, (129, 64, 56), {}),
        (test_matmul, (129, 61, 64), {}),
        (test_addmm, (128, 256, 512), {}),
        (test_addmm, (128, 256, 512), {"bias_rank": 2}),
        (test_addmm, (129, 61, 56), {}),
        (test_addmm2, (129, 61, 56), {}),
        (test_addmm, (129*4, 61*4, 56*4), {}),
        (test_addmm2, (129*4, 61*4, 56*4), {}),
    ]
    failed = 0
    for test, shape, kwargs in cases:
        print(f"Running {test.__name__}: (M, K, N)={shape}, {kwargs}", flush=True)
        try:
            test(device, *shape, **kwargs)
        except SystemExit as error:
            if error.code != 1:
                raise
            failed += 1
    print(f"FP16 tests: {len(cases) - failed} passed, {failed} failed", flush=True)
    if failed:
        sys.exit(1)
