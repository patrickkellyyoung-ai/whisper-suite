import platform
import psutil
import subprocess
import json


def detect_hardware():
    hardware_info = {}

    # Detect OS
    hardware_info['OS'] = platform.system() + ' ' + platform.release()

    # Detect CPU cores
    hardware_info['CPU Cores'] = psutil.cpu_count(logical=True)

    # Detect AVX2/AVX-512 flags
    avx_flags = check_avx_flags()
    hardware_info['AVX Flags'] = avx_flags

    # Detect RAM
    ram = psutil.virtual_memory()
    hardware_info['Total RAM'] = ram.total
    hardware_info['Available RAM'] = ram.available

    # Detect CUDA GPUs
    gpus = detect_cuda_gpus()
    hardware_info['GPUs'] = gpus

    return hardware_info


def check_avx_flags():
    try:
        output = subprocess.check_output(['lscpu']).decode()
        avx_flags = []
        if 'avx2' in output:
            avx_flags.append('AVX2')
        if 'avx512' in output:
            avx_flags.append('AVX-512')
        return avx_flags
    except Exception as e:
        return str(e)


def detect_cuda_gpus():
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader']).decode()
        gpus = []
        for line in output.strip().split('\n'):
            name, total, free = line.split(',')
            gpus.append({'name': name.strip(), 'total_memory': total.strip(), 'free_memory': free.strip()})
        return gpus
    except Exception as e:
        return str(e)


if __name__ == '__main__':
    hardware_info = detect_hardware()
    print(json.dumps(hardware_info, indent=4))