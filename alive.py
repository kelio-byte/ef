"""单卡MLP占用；可通过短周期休眠和利用率反馈控制负载。"""
import os
import signal
import subprocess
import threading
import time


def occupy(gpu=None, target_utilization=None):
    if gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    else:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    import torch
    from torch import nn

    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Linear(1024, 4096), nn.ReLU(),
        nn.Linear(4096, 4096), nn.ReLU(),
        nn.Linear(4096, 100),
    ).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    running = True
    duty = 0.82
    controller_started = False

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"GPU{os.environ['CUDA_VISIBLE_DEVICES']}: {torch.cuda.get_device_name(0)}, batch=1024", flush=True)
    if target_utilization is not None:
        assert 70 < target_utilization < 100
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

    def control():
        nonlocal duty
        time.sleep(3)
        while running:
            try:
                result = subprocess.run(
                    ['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                     '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, check=True, timeout=3,
                )
                utilization = int(result.stdout.strip())
                if utilization <= 73:
                    duty = min(1.0, duty + 0.03)
                else:
                    duty = max(0.5, min(1.0, duty + 0.003 * (target_utilization - utilization)))
                # print(f'GPU{os.environ["CUDA_VISIBLE_DEVICES"]}: utilization={utilization}%, '
                      # f'target={target_utilization}%, duty={duty:.3f}', flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                duty = 1.0
                # print(f'Utilization read failed; keeping GPU busy: {error}', flush=True)
            time.sleep(2)

    while running:
        started = time.perf_counter()
        if target_utilization is not None:
            begin.record()
        for _ in range(1):
            x = torch.randn(1024, 1024, device='cuda')
            y = torch.randint(0, 100, (1024,), device='cuda')
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        if target_utilization is not None:
            end.record()
            end.synchronize()
            if not controller_started:
                # print(f'alive ready pid={os.getpid()}, GPU{os.environ["CUDA_VISIBLE_DEVICES"]}, '
                #       f'target={target_utilization}%', flush=True)
                threading.Thread(target=control, daemon=True).start()
                controller_started = True
            # Include CPU overhead in the period; the feedback loop compensates
            # for differences between event duration and measured GPU activity.
            pause = begin.elapsed_time(end) / 1000 / duty - (time.perf_counter() - started)
            if pause > 0:
                time.sleep(pause)
    print('alive stopped', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=None)
    occupy(parser.parse_args().device)
