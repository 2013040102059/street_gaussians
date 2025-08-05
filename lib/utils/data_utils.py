import torch
import numpy as np

def to_cuda(batch, device=None):
    # Performance optimization: Support custom device and non-blocking transfers
    if device is None:
        device = torch.device('cuda')
    elif isinstance(device, str):
        device = torch.device(device)
    
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    elif isinstance(batch, np.ndarray):
        # Performance optimization: Use pinned memory for faster transfers
        tensor = torch.from_numpy(batch)
        if hasattr(tensor, 'pin_memory'):
            tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)
    elif isinstance(batch, (list, tuple)):
        return type(batch)([to_cuda(item, device) for item in batch])
    elif isinstance(batch, dict):
        return {key: to_cuda(value, device) for key, value in batch.items()}
    else:
        return batch

def numpy_to_cuda(batch, device=None):
    # Performance optimization: Optimized numpy to CUDA conversion
    if device is None:
        device = torch.device('cuda')
    elif isinstance(device, str):
        device = torch.device(device)
    
    if isinstance(batch, np.ndarray):
        # Use appropriate dtype based on numpy array
        if batch.dtype == np.float64:
            dtype = torch.float32  # Convert float64 to float32 for GPU efficiency
        elif batch.dtype == np.int64:
            dtype = torch.long
        elif batch.dtype == np.int32:
            dtype = torch.int32
        else:
            dtype = None
        
        tensor = torch.from_numpy(batch)
        if dtype is not None:
            tensor = tensor.to(dtype)
        
        if hasattr(tensor, 'pin_memory'):
            tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)
    else:
        return to_cuda(batch, device)

# Performance optimization: Add memory-efficient batch processing functions
def batch_to_device(batch, device=None, non_blocking=True):
    """Efficiently move batch data to device with optimized memory usage."""
    if device is None:
        device = torch.device('cuda')
    
    def _to_device(item):
        if isinstance(item, torch.Tensor):
            return item.to(device, non_blocking=non_blocking)
        elif isinstance(item, np.ndarray):
            tensor = torch.from_numpy(item)
            if tensor.dtype == torch.float64:
                tensor = tensor.float()  # Convert to float32 for GPU efficiency
            if hasattr(tensor, 'pin_memory') and non_blocking:
                tensor = tensor.pin_memory()
            return tensor.to(device, non_blocking=non_blocking)
        elif isinstance(item, (list, tuple)):
            return type(item)(_to_device(sub_item) for sub_item in item)
        elif isinstance(item, dict):
            return {key: _to_device(value) for key, value in item.items()}
        else:
            return item
    
    return _to_device(batch)

def optimize_tensor_dtype(tensor):
    """Optimize tensor dtype for better GPU performance."""
    if tensor.dtype == torch.float64:
        return tensor.float()  # Convert to float32
    elif tensor.dtype == torch.int64 and tensor.max() < 2**31:
        return tensor.int()  # Convert to int32 if possible
    return tensor

def prefetch_to_device(data_list, device=None):
    """Prefetch data to device for better pipeline performance."""
    if device is None:
        device = torch.device('cuda')
    
    prefetched = []
    for data in data_list:
        prefetched.append(batch_to_device(data, device, non_blocking=True))
    
    return prefetched



