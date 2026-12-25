"""Redirect CUDA calls in the Python process launched by run_mps.sh."""
import torch

def _mps_ok():
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False

def _dev():
    if _mps_ok():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

_DEV = _dev()



def _tensor_cuda(self, *args, **kwargs):
    return self.to(_DEV)


def _module_cuda(self, *args, **kwargs):
    return self.to(_DEV)


torch.Tensor.cuda = _tensor_cuda
torch.nn.Module.cuda = _module_cuda

# Legacy tensor constructors, such as torch.cuda.FloatTensor(...).
if not torch.cuda.is_available():
    _map = {
        'FloatTensor': torch.FloatTensor, 'DoubleTensor': torch.DoubleTensor,
        'LongTensor': torch.LongTensor, 'ByteTensor': torch.ByteTensor,
        'BoolTensor': torch.BoolTensor, 'HalfTensor': torch.HalfTensor,
        'IntTensor': torch.IntTensor, 'ShortTensor': torch.ShortTensor,
    }
    for _name, _fn in _map.items():
        if hasattr(torch.cuda, _name):
            setattr(torch.cuda, _name, _fn)

# Tolerate empty_cache failures in PyTorch builds without CUDA.
try:
    _orig_empty_cache = torch.cuda.empty_cache

    def _empty_cache():
        try:
            _orig_empty_cache()
        except Exception:
            pass

    torch.cuda.empty_cache = _empty_cache
except Exception:
    pass

print(f'[mps_adapt] CUDA calls redirected to {_DEV} (MPS={_mps_ok()})')
